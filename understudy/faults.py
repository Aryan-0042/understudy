"""Seeded fault injection at the raw-packet level.

Taxonomy follows Ni et al. (ACM TOSN 2009): outlier/spike, stuck-at, excessive noise,
calibration faults (offset, gain, drift), plus hardware/link faults (dropout,
intermittent packet loss, saturation) and modality-specific ones (occlusion,
loose mount). Faults change the *raw data*, never the features, so the engine sees
exactly what it would see from a real broken sensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

from .contracts import Packet

KINDS = ("dropout", "intermittent", "stuck", "noise", "gain_drift", "drift", "saturation",
         "loose_mount", "occlusion", "spike")

LABELS = {
    "dropout": "disconnect", "intermittent": "intermittent packets", "stuck": "stuck value",
    "noise": "excessive noise", "gain_drift": "gain drift", "drift": "offset drift", "saturation": "saturation",
    "loose_mount": "loose mount", "occlusion": "occluded", "spike": "spikes",
}


@dataclass
class Fault:
    sensor: str
    kind: str
    t_start: float
    duration_s: float = float("inf")
    severity: float = 1.0
    id: int = 0

    def active(self, t: float) -> bool:
        return self.t_start <= t < self.t_start + self.duration_s


@dataclass
class FaultInjector:
    seed: int = 0
    faults: list[Fault] = field(default_factory=list)
    _next_id: int = 1
    _last: dict[str, Packet] = field(default_factory=dict)
    # Typical spread (std) of each slow scalar sensor in training data. A packet from such a sensor holds one or two
    # samples, so its own std says nothing about scale; fault sizes are then relative to this. Empty = packet-based.
    scales: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def add(self, sensor: str, kind: str, t_start: float, duration_s: float = float("inf"),
            severity: float = 1.0) -> Fault:
        if kind not in KINDS:
            raise ValueError(f"Unknown fault kind {kind}; choose from {KINDS}")
        f = Fault(sensor, kind, t_start, duration_s, severity, self._next_id)
        self._next_id += 1
        self.faults.append(f)
        return f

    def clear(self, sensor: str | None = None, t: float | None = None) -> list[Fault]:
        """End matching active faults now (or remove all if t is None)."""
        ended = []
        for f in self.faults:
            if sensor is None or f.sensor == sensor:
                if t is None:
                    f.duration_s = 0
                elif f.active(t):
                    f.duration_s = max(0.0, t - f.t_start)
                    ended.append(f)
        self.faults = [f for f in self.faults if f.duration_s > 0]
        return ended

    def active(self, t: float) -> list[Fault]:
        return [f for f in self.faults if f.active(t)]

    def apply(self, p: Packet) -> Packet | None:
        """Return the (possibly corrupted) packet, or None if it is lost."""
        fs = [f for f in self.faults if f.sensor == p.sensor and f.active(p.t0)]
        out: Packet | None = p
        for f in fs:
            if out is None:
                break
            out = self._apply_one(f, out)
        # Remember the last packet that carried data: a sparse sensor (e.g. an RTD) sends empty packets in between, and
        # "stuck" must freeze its last real value, not an empty one (benchmark run 1 bug: stuck was then a no-op).
        if out is not None and len(out.data) and p.sensor not in [f.sensor for f in fs if f.kind == "stuck"]:
            self._last[p.sensor] = out
        return out

    def _apply_one(self, f: Fault, p: Packet) -> Packet | None:
        k, s = f.kind, f.severity
        d = p.data
        if k == "dropout":
            return None
        if k == "intermittent":
            return None if self.rng.random() < min(0.95, 0.5 * s) else p
        if k == "stuck":
            last = self._last.get(p.sensor)
            if d.ndim == 3:                       # frames: repeat the last frame
                ref = last.data[-1] if last is not None and len(last.data) else (d[0] if len(d) else d)
                return Packet(p.sensor, p.t0, p.rate, np.repeat(ref[None], len(d), axis=0), p.times)
            if p.rate == 0 and p.times is None:   # event stream: stuck means no events
                return Packet(p.sensor, p.t0, p.rate, d[:0], p.times)
            if d.ndim == 2:                       # multichannel: repeat the last row
                ref = last.data[-1] if last is not None and len(last.data) else (d[0] if len(d) else None)
                return p if ref is None else Packet(p.sensor, p.t0, p.rate, np.repeat(ref[None], len(d), axis=0), p.times)
            val = float(last.data[-1]) if last is not None and len(last.data) else (float(d[0]) if len(d) else 0.0)
            return Packet(p.sensor, p.t0, p.rate, np.full_like(d, val), p.times)
        if k in ("noise", "spike"):
            if p.rate == 0 and p.times is None:
                return p
            sd = self.scales.get(p.sensor) or (float(np.std(d)) if len(d) else 0.0)
            if k == "noise":
                noisy = d + self.rng.normal(0, max(sd, 1e-3) * 1.5 * s, d.shape).astype(d.dtype)
            else:
                noisy = d.copy()
                idx = self.rng.random(d.shape) < (0.1 * s if p.sensor in self.scales else 0.002 * s)
                noisy[idx] += (8 * max(sd, 1e-3) * self.rng.choice([-1, 1], idx.sum())).astype(d.dtype)
            return Packet(p.sensor, p.t0, p.rate, noisy, p.times)
        if k == "gain_drift":
            g = 1.0 + 0.04 * s * max(0.0, p.t0 - f.t_start)          # +4 %/s
            return Packet(p.sensor, p.t0, p.rate, (d * g).astype(d.dtype), p.times)
        if k == "drift":
            # units/s: 0.15 C/s on the twin RTD; for scaled sensors 2% of the training spread per second per severity
            rate = 0.02 * self.scales[p.sensor] if p.sensor in self.scales else 0.15
            off = rate * s * max(0.0, p.t0 - f.t_start)
            if d.ndim == 2:                       # multichannel: drift on the first channel only (IMU: gyro z bias)
                dd = d.copy()
                dd[:, 0] = dd[:, 0] + off
                return Packet(p.sensor, p.t0, p.rate, dd.astype(d.dtype), p.times)
            return Packet(p.sensor, p.t0, p.rate, (d + off).astype(d.dtype), p.times)
        if k == "saturation":
            if d.ndim != 1 or p.rate == 0:
                return p
            # Front-end over-driven: gain x3 and hard clipping at the previous peak level
            # (or at digital full scale for audio). Produces flat-topped waveforms.
            lim = 1.0 if p.sensor == "mic" else max(float(np.max(np.abs(d))), 1e-6)
            return Packet(p.sensor, p.t0, p.rate, np.clip(d * 3 * s, -lim, lim).astype(d.dtype), p.times)
        if k == "loose_mount":
            # A loose magnetic mount decouples the sensor: much lower gain, and high
            # frequencies are lost. Silent: the signal still looks like vibration.
            if d.ndim != 1 or p.rate == 0:
                return p
            x = d.astype(np.float64) * (0.3 / max(s, 0.3))
            y = lfilter([0.15], [1.0, -0.85], x)          # one-pole low-pass: high frequencies lost
            return Packet(p.sensor, p.t0, p.rate, y.astype(d.dtype), p.times)
        if k == "occlusion":
            if d.ndim == 3:
                amb = float(np.median(d)) if d.size else 25.0
                return Packet(p.sensor, p.t0, p.rate, np.full_like(d, amb) + self.rng.normal(0, 0.05, d.shape).astype(d.dtype), p.times)
            return Packet(p.sensor, p.t0, p.rate, (d * 0.05).astype(d.dtype), p.times)
        return p
