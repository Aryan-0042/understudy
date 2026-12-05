"""Pump + 4-pole induction motor twin.

Physics used (sources in disclosure/disclosure.md):
- Shaft speed: synchronous speed 1500 rpm at 50 Hz mains, minus load-dependent slip.
- Vibration (accelerometers, in g): 1X imbalance (amplitude grows with speed^2), 2X
  misalignment, vane-pass at 6X, 2x line-frequency electrical vibration, and for an
  outer-race bearing defect an impulse train at BPFO = (N/2) f_r (1 - d/D cos phi), each
  impulse ringing a ~3 kHz structural resonance. Sensor modelled on PCB 603C01:
  100 mV/g, usable 0.5-10 kHz, saturates at +/-50 g.
- Microphone: near-field sound from the same sources plus plant noise, digitised like
  a TDK ICS-43434 (-26 dBFS at 94 dB SPL => full scale = 120 dB SPL = 20 Pa,
  SNR 65 dBA => self-noise about 29 dBA).
- Motor current: 50 Hz line component, RMS grows with load, plus small eccentricity
  sidebands at f_line +/- f_r (lets speed be recovered from current too).
- Temperatures: first-order RC thermal model of the drive-end bearing; PT100 RTD
  reading and a FLIR Lepton 3.5-like thermal camera (160x120 @ 8.7 Hz, 50 mK NETD).

Assumed parameters are marked [A]; they are plausible, not measured on real hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from ..contracts import Packet

G = 9.81
P_FS = 20.0           # Pa at digital full scale (ICS-43434: -26 dBFS @ 94 dB SPL -> 120 dB SPL = 20 Pa)
P_REF = 20e-6


@dataclass
class BearingGeometry:
    n_balls: int = 9
    d_mm: float = 7.94     # ball diameter (6205-type, [U] check vs CWRU docs)
    D_mm: float = 39.04    # pitch diameter
    contact_deg: float = 0.0

    def bpfo_ratio(self) -> float:
        c = np.cos(np.deg2rad(self.contact_deg))
        return self.n_balls / 2 * (1 - self.d_mm / self.D_mm * c)

    def bpfi_ratio(self) -> float:
        c = np.cos(np.deg2rad(self.contact_deg))
        return self.n_balls / 2 * (1 + self.d_mm / self.D_mm * c)


STATES = ("OFF", "NORMAL", "IMBALANCE", "MISALIGNMENT", "BEARING_OUTER_RACE", "OVERLOAD")


@dataclass
class Segment:
    duration_s: float
    state: str = "NORMAL"
    load: float = 0.7          # fraction of rated load
    severity: float = 1.0      # fault severity multiplier


@dataclass
class TruthSample:
    t: float
    state: str
    load: float
    rpm: float
    bearing_temp: float


@dataclass
class MachineTwin:
    """Generates raw sensor packets chunk by chunk with continuous phases and state."""

    script: list[Segment]
    seed: int = 0
    line_hz: float = 50.0
    poles: int = 4
    vanes: int = 6
    fs_vib: float = 25600.0
    fs_mic: float = 16000.0
    fs_cur: float = 5000.0
    thermal_hz: float = 8.7
    rtd_hz: float = 1.0
    resonance_hz: float = 3000.0      # [A] housing resonance excited by bearing impacts
    t_amb: float = 30.0
    tau_thermal_s: float = 240.0      # [A] shortened from ~20 min so the demo shows heating in minutes
    bearing: BearingGeometry = field(default_factory=BearingGeometry)
    loop: bool = True
    unit_serial: int = 1          # fixed per physical unit: calibration offsets don't change between runs

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.t = 0.0
        self.phase = np.zeros(8)              # 1X, 2X, vane, line, sideband-, sideband+, 2xline, spare
        self.bearing_temp = self.t_amb + 20.0
        self.next_impact_t = 0.0
        self.next_rev_t = 0.0
        self.next_thermal_t = 0.0
        self.next_rtd_t = 0.0
        self._vib_tail = {"acc_de": np.zeros(0), "acc_pump": np.zeros(0)}
        self._mic_tail = np.zeros(0)
        self._lp_state_mic = None
        unit_rng = np.random.default_rng(10_000 + self.unit_serial)
        self.cam_bias = float(unit_rng.normal(0, 0.8))   # radiometric offset of THIS camera, within +/-5 C spec
        self._mic_b, self._mic_a = signal.butter(2, [80, 6000], btype="band", fs=self.fs_mic)
        self._mic_zi = signal.lfilter_zi(self._mic_b, self._mic_a) * 0
        self._script_total = sum(s.duration_s for s in self.script)

    # ---- scenario ---------------------------------------------------------------------------
    def segment_at(self, t: float) -> Segment:
        if self._script_total <= 0:
            return Segment(1.0)
        tt = t % self._script_total if self.loop else min(t, self._script_total - 1e-9)
        acc = 0.0
        for s in self.script:
            acc += s.duration_s
            if tt < acc:
                return s
        return self.script[-1]

    def operating_point(self, t: float) -> tuple[str, float, float, float]:
        seg = self.segment_at(t)
        if seg.state == "OFF":
            return "OFF", 0.0, 0.0, seg.severity
        # OVERLOAD means running above rated load (>= 110 %), not "more than this segment's load"
        load = 1.12 + 0.12 * (seg.severity - 1.0) if seg.state == "OVERLOAD" else seg.load
        load += 0.04 * np.sin(2 * np.pi * t / 37.0)          # gentle process variation
        slip = 0.008 + 0.022 * load
        rpm = 60 * self.line_hz / (self.poles / 2) * (1 - slip)
        return seg.state, float(load), float(rpm), seg.severity

    def truth(self) -> TruthSample:
        st, load, rpm, _ = self.operating_point(self.t)
        return TruthSample(self.t, st, load, rpm, self.bearing_temp)

    # ---- generation -------------------------------------------------------------------------
    def step(self, dt: float) -> list[Packet]:
        """Advance the twin by dt seconds and return one packet per sensor."""
        t0 = self.t
        state, load, rpm, sev = self.operating_point(t0 + dt / 2)
        fr = rpm / 60.0
        running = state != "OFF"
        pkts: list[Packet] = []

        # --- vibration (two accelerometers) ---
        n_v = int(round(dt * self.fs_vib))
        tv = np.arange(n_v) / self.fs_vib
        a1 = 0.025 * (fr / 25) ** 2 * (4.0 * sev if state == "IMBALANCE" else 1.0)
        a2 = 0.006 * (5.0 * sev if state == "MISALIGNMENT" else 1.0)
        av = 0.012 * (0.3 + load)
        a_line = 0.004 if running else 0.0
        ph = self.phase
        comp1 = a1 * np.sin(ph[0] + 2 * np.pi * fr * tv) if running else 0
        comp2 = a2 * np.sin(ph[1] + 2 * np.pi * 2 * fr * tv) if running else 0
        compv = av * np.sin(ph[2] + 2 * np.pi * self.vanes * fr * tv) if running else 0
        comp_e = a_line * np.sin(ph[6] + 2 * np.pi * 2 * self.line_hz * tv)
        impulses = np.zeros(n_v)
        bear_amp = 0.0
        if running and state == "BEARING_OUTER_RACE":
            bpfo = self.bearing.bpfo_ratio() * fr
            bear_amp = 0.35 * sev
            while self.next_impact_t < t0:
                self.next_impact_t += 1 / bpfo
            while self.next_impact_t < t0 + dt:
                idx = int((self.next_impact_t - t0) * self.fs_vib)
                if 0 <= idx < n_v:
                    impulses[idx] += bear_amp * (1 + 0.2 * self.rng.normal())
                self.next_impact_t += (1 / bpfo) * (1 + 0.01 * self.rng.normal())   # 1% slip jitter
        else:
            self.next_impact_t = t0 + dt
        kern_t = np.arange(int(0.006 * self.fs_vib)) / self.fs_vib
        kernel = np.exp(-2 * np.pi * 0.05 * self.resonance_hz * kern_t) * np.sin(2 * np.pi * self.resonance_hz * kern_t)
        bursts = signal.oaconvolve(impulses, kernel)
        for sid, w_bear, w_vane, w_1x in (("acc_de", 1.0, 0.6, 1.0), ("acc_pump", 0.35, 1.4, 0.8)):
            x = w_1x * comp1 + comp2 + w_vane * compv + comp_e
            x = np.asarray(x, dtype=float) + np.zeros(n_v)
            b = bursts * w_bear
            tail = self._vib_tail[sid]
            b[: len(tail)] += tail[: len(b)]
            self._vib_tail[sid] = b[n_v:].copy()
            x = x + b[:n_v]
            noise_g = 0.0015 * (1 + load) if running else 0.0004
            x += self.rng.normal(0, noise_g, n_v)
            x = np.clip(x, -50, 50)                       # 603C01 range +/-50 g
            pkts.append(Packet(sid, t0, self.fs_vib, x.astype(np.float32)))

        # --- tachometer pulses (once per revolution) ---
        times = []
        if running:
            if self.next_rev_t < t0:
                self.next_rev_t = t0 + (1 / fr) * self.rng.random()
            while self.next_rev_t < t0 + dt:
                times.append(self.next_rev_t + self.rng.normal(0, 50e-6))
                self.next_rev_t += 1 / fr
        pkts.append(Packet("tacho", t0, 0.0, np.asarray(times, dtype=np.float64)))

        # --- microphone (pressure -> digital full-scale units) ---
        n_m = int(round(dt * self.fs_mic))
        tm = np.arange(n_m) / self.fs_mic
        p = np.zeros(n_m)
        if running:
            p += 0.8 * (0.3 + load) * np.sin(ph[2] + 2 * np.pi * self.vanes * fr * tm)      # vane-pass tone
            p += 0.25 * (fr / 25) ** 2 * (3.0 * sev if state == "IMBALANCE" else 1.0) * np.sin(ph[0] + 2 * np.pi * fr * tm)
            if bear_amp > 0:
                imp_m = signal.resample_poly(impulses, 5, 8)[:n_m] if n_v else np.zeros(n_m)
                km = np.exp(-2 * np.pi * 0.05 * self.resonance_hz * np.arange(int(0.006 * self.fs_mic)) / self.fs_mic) * \
                    np.sin(2 * np.pi * self.resonance_hz * np.arange(int(0.006 * self.fs_mic)) / self.fs_mic)
                bm = signal.oaconvolve(imp_m * 6.0, km)
                tail = self._mic_tail
                bm[: len(tail)] += tail[: len(bm)]
                self._mic_tail = bm[n_m:].copy()
                p += bm[:n_m]
            plant = self.rng.normal(0, 1.0 + 0.6 * load, n_m)
        else:
            plant = self.rng.normal(0, 0.15, n_m)
        plant_f, self._mic_zi = signal.lfilter(self._mic_b, self._mic_a, plant, zi=self._mic_zi)
        p += plant_f
        x = p / P_FS + self.rng.normal(0, 2.8e-5, n_m)                 # 29 dBA self-noise
        x = np.clip(x, -1, 1)                                          # AOP 120 dB SPL
        pkts.append(Packet("mic", t0, self.fs_mic, x.astype(np.float32)))

        # --- motor current ---
        n_c = int(round(dt * self.fs_cur))
        tc = np.arange(n_c) / self.fs_cur
        i_rms = (6.0 + 18.0 * load) if running else 0.0
        amp = np.sqrt(2) * i_rms
        cur = amp * np.sin(ph[3] + 2 * np.pi * self.line_hz * tc)
        if running:
            cur += 0.012 * amp * np.sin(ph[4] + 2 * np.pi * (self.line_hz - fr) * tc)
            cur += 0.012 * amp * np.sin(ph[5] + 2 * np.pi * (self.line_hz + fr) * tc)
        cur += self.rng.normal(0, 0.05, n_c)
        pkts.append(Packet("current", t0, self.fs_cur, cur.astype(np.float32)))

        # --- thermal model (RC): steady-state rise grows with load, speed and bearing damage ---
        p_rel = (0.2 + 0.9 * load + (0.6 * sev if state == "BEARING_OUTER_RACE" else 0.0)) if running else 0.0
        t_ss = self.t_amb + 28.0 * p_rel
        self.bearing_temp += (t_ss - self.bearing_temp) * (1 - np.exp(-dt / self.tau_thermal_s))

        # RTD (PT100, ~1 Hz, +/-0.1 C noise)
        rt, rv = [], []
        while self.next_rtd_t < t0 + dt:
            if self.next_rtd_t >= t0:
                rt.append(self.next_rtd_t)
                rv.append(self.bearing_temp + self.rng.normal(0, 0.08))
            self.next_rtd_t += 1 / self.rtd_hz
        pkts.append(Packet("rtd", t0, 0.0, np.asarray(rv, dtype=np.float32), times=np.asarray(rt)))

        # Thermal camera frames (160x120 @ 8.7 Hz)
        ft, frames = [], []
        while self.next_thermal_t < t0 + dt:
            if self.next_thermal_t >= t0:
                ft.append(self.next_thermal_t)
                frames.append(self._thermal_frame())
            self.next_thermal_t += 1 / self.thermal_hz
        data = np.stack(frames) if frames else np.zeros((0, 120, 160), dtype=np.float32)
        pkts.append(Packet("thermal", t0, 0.0, data, times=np.asarray(ft)))

        # advance phases
        for k, f in enumerate((fr, 2 * fr, self.vanes * fr, self.line_hz, self.line_hz - fr, self.line_hz + fr, 2 * self.line_hz)):
            self.phase[k] = (self.phase[k] + 2 * np.pi * f * dt) % (2 * np.pi)
        self.t = t0 + dt
        return pkts

    _grid = None

    def _thermal_frame(self) -> np.ndarray:
        if MachineTwin._grid is None:
            yy, xx = np.mgrid[0:120, 0:160]
            MachineTwin._grid = (yy, xx)
        yy, xx = MachineTwin._grid
        img = np.full((120, 160), self.t_amb, dtype=np.float32)
        body = (xx > 25) & (xx < 115) & (yy > 35) & (yy < 95)
        img[body] = self.t_amb + 0.65 * (self.bearing_temp - self.t_amb)
        hot = np.exp(-(((xx - 110) / 9.0) ** 2 + ((yy - 64) / 9.0) ** 2))
        img += (self.bearing_temp + 1.5 - img) * hot.astype(np.float32)
        img += self.cam_bias
        img += self.rng.normal(0, 0.05, img.shape).astype(np.float32)   # NETD 50 mK
        return img


def demo_script() -> list[Segment]:
    """A varied loop used for the live demo and as a default."""
    return [
        Segment(120, "NORMAL", 0.7),
        Segment(60, "NORMAL", 0.45),
        Segment(90, "BEARING_OUTER_RACE", 0.7, 1.0),
        Segment(60, "IMBALANCE", 0.6, 1.0),
        Segment(60, "MISALIGNMENT", 0.75, 1.0),
        Segment(45, "OVERLOAD", 0.9),
        Segment(30, "OFF", 0.0),
    ]
