"""Feature + quality plugins, one per modality type.

Each plugin takes the raw window for one sensor and returns two dicts:
  values  -> physical quantities and auxiliary features (e.g. vibration 1X frequency)
  quality -> signal-quality indicators used only by the health monitor

A plugin never sees other sensors. Cross-sensor reasoning happens later in the
health monitor and the estimators.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

G = 9.81
NAN = float("nan")


@dataclass
class Window:
    """Raw data of one sensor inside [t_start, t_end)."""

    sensor: str
    t_start: float
    t_end: float
    rate: float
    samples: np.ndarray            # sampled signal (n,) or values for event/frame streams
    times: np.ndarray | None       # timestamps for events/frames/irregular samples
    frames: np.ndarray | None = None

    @property
    def empty(self) -> bool:
        if self.frames is not None:
            return len(self.frames) == 0
        if self.rate == 0 and self.times is not None:
            return len(self.times) == 0
        return len(self.samples) == 0


Plugin = Callable[[Window, dict[str, Any]], tuple[dict[str, float], dict[str, float]]]
REGISTRY: dict[str, Plugin] = {}


def plugin(modality: str) -> Callable[[Plugin], Plugin]:
    def deco(fn: Plugin) -> Plugin:
        REGISTRY[modality] = fn
        return fn
    return deco


def _stuck_ratio(x: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    d = np.diff(x)
    return float(np.mean(d == 0))


def _peak_interp(mag: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> tuple[float, float, float]:
    """Find the largest peak in [lo, hi] Hz with parabolic interpolation.

    Returns (frequency, magnitude, snr_db). Parabolic interpolation on a Hann-windowed
    spectrum recovers sub-bin frequency, which matters: 0.5 Hz bins would mean 30 rpm steps.
    """
    idx = np.where((freqs >= lo) & (freqs <= hi))[0]
    if len(idx) < 3:
        return NAN, NAN, NAN
    k = idx[np.argmax(mag[idx])]
    if k <= 0 or k >= len(mag) - 1:
        return float(freqs[k]), float(mag[k]), NAN
    a, b, c = np.log(mag[k - 1] + 1e-20), np.log(mag[k] + 1e-20), np.log(mag[k + 1] + 1e-20)
    p = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    # The parabola is only valid at a true local peak (|p| <= 0.5). At the edge of the band the largest bin inside it
    # can sit on a slope, p then blows up, exp() underflows to 0 and log10 raised: a healthy pump session crashed
    # after ~4.7 minutes this way. Clamp to the neighbouring half-bins.
    p = min(0.5, max(-0.5, p))
    df = freqs[1] - freqs[0]
    f = float(freqs[k] + p * df)
    amp = float(np.exp(b - 0.25 * (a - c) * p))
    floor = float(np.median(mag[idx])) + 1e-20
    if not (amp > 0 and math.isfinite(amp)):
        return f, amp, NAN
    return f, amp, 20 * math.log10(amp / floor)


@plugin("vibration")
def vibration(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    x = np.asarray(w.samples, dtype=np.float64)
    keys = ("vel_rms", "f1x", "a1x", "a2x", "env_bpfo", "kurtosis", "crest")
    if len(x) < 1024:
        return {k: NAN for k in keys}, {"present": 0.0}
    fs = w.rate
    x = x - x.mean()
    n = len(x)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(x * win)) * 2 / (n * 0.5)          # amplitude spectrum in g
    freqs = np.fft.rfftfreq(n, 1 / fs)
    # velocity RMS in the ISO 10-1000 Hz band: v(f) = a(f) * g / (2 pi f)
    band = (freqs >= 10) & (freqs <= 1000)
    v_amp = spec[band] * G / (2 * np.pi * freqs[band]) * 1000      # mm/s amplitude per bin
    vel_rms = float(np.sqrt(np.sum(v_amp ** 2) / 2) / math.sqrt(1.5))   # /sqrt(1.5): Hann ENBW correction
    f1x, a1x, snr1 = _peak_interp(spec, freqs, *cfg.get("search_1x_hz", (10.0, 40.0)))
    a2x = NAN
    if not math.isnan(f1x):
        _, a2x, _ = _peak_interp(spec, freqs, 2 * f1x - 1.0, 2 * f1x + 1.0)
    # envelope analysis around the structural resonance -> amplitude at BPFO
    env_bpfo = NAN
    lo, hi = cfg.get("envelope_band_hz", (2000.0, 4500.0))
    if fs > 2 * hi and not math.isnan(f1x):
        sos = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
        env = env - env.mean()
        es = np.abs(np.fft.rfft(env * win)) * 2 / (n * 0.5)
        bp = cfg.get("bpfo_ratio", 3.585) * f1x
        _, env_bpfo, _ = _peak_interp(es, freqs, bp - 1.5, bp + 1.5)
    sd = x.std() + 1e-12
    kurt = float(np.mean((x / sd) ** 4))
    crest = float(np.max(np.abs(x)) / sd)
    rng = float(cfg.get("range", 50.0))
    hf = (freqs > 6000) & (freqs < min(fs / 2, 10000))
    quality = {
        "present": 1.0,
        "std": float(sd),
        "stuck": _stuck_ratio(x),
        "saturation": float(np.mean(np.abs(x) >= 0.98 * rng)),
        "noise_floor_db": float(20 * np.log10(np.median(spec[hf]) + 1e-12)) if hf.any() else NAN,
        "snr_1x_db": float(snr1) if not math.isnan(snr1) else 0.0,
    }
    values = {"vel_rms": vel_rms, "f1x": f1x if snr1 > 12 else NAN, "a1x": a1x, "a2x": a2x,
              "env_bpfo": env_bpfo, "kurtosis": kurt, "crest": crest}
    return values, quality


@plugin("pulse")
def pulse(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Tachometer: speed from the median time between once-per-rev pulses."""
    times = np.sort(np.asarray(w.samples if w.times is None else w.times, dtype=np.float64))
    times = times[(times >= w.t_start) & (times < w.t_end)]
    if len(times) == 0:
        # No pulses: either the shaft is stopped or the sensor is dead. The health
        # monitor tells these apart using the other sensors (vibration, current).
        return {"rpm": 0.0}, {"present": 0.0, "pulses": 0.0}
    if len(times) < 3:
        return {"rpm": NAN}, {"present": 0.5, "pulses": float(len(times))}
    per = np.diff(times)
    rpm = 60.0 / float(np.median(per))
    jitter = float(np.std(per) / (np.mean(per) + 1e-12))
    return {"rpm": rpm}, {"present": 1.0, "pulses": float(len(times)), "jitter": jitter}


@plugin("audio")
def audio(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    x = np.asarray(w.samples, dtype=np.float64)
    if len(x) < 256:
        return {"level_db": NAN, "hf_ratio": NAN, "tone_vane": NAN}, {"present": 0.0}
    fs = w.rate
    p_fs = float(cfg.get("pa_full_scale", 20.0))
    rms = float(np.sqrt(np.mean(x ** 2))) + 1e-12
    level = 20 * math.log10(rms * p_fs / 20e-6)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    e = spec ** 2
    hf_ratio = float(e[freqs > 2000].sum() / (e.sum() + 1e-20))
    quality = {"present": 1.0, "std": float(x.std()), "stuck": _stuck_ratio(x),
               "clip": float(np.mean(np.abs(x) >= 0.999)), "hf_ratio": hf_ratio}
    return {"level_db": level, "hf_ratio": hf_ratio, "tone_vane": float(np.max(spec[(freqs > 100) & (freqs < 250)]) if len(freqs) else NAN)}, quality


@plugin("current")
def current(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    x = np.asarray(w.samples, dtype=np.float64)
    if len(x) < 512:
        return {"rms": NAN, "f_side": NAN}, {"present": 0.0}
    fs = w.rate
    line = float(cfg.get("line_hz", 50.0))
    rms = float(np.sqrt(np.mean(x ** 2)))
    n = len(x)
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n))) * 2 / (n * 0.5)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    f_side, _, snr = _peak_interp(spec, freqs, line - 40.0, line - 8.0)
    quality = {"present": 1.0, "std": float(x.std()), "stuck": _stuck_ratio(x),
               "saturation": float(np.mean(np.abs(x) >= 0.98 * float(cfg.get("range", 200.0))))}
    return {"rms": rms, "f_side": f_side if snr > 10 and rms > 1.0 else NAN}, quality


@plugin("scalar")
def scalar(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    v = np.asarray(w.samples, dtype=np.float64)
    if len(v) == 0:
        return {"mean": NAN}, {"present": 0.0}
    q = {"present": 1.0, "n": float(len(v)), "stuck": _stuck_ratio(v) if len(v) >= 3 else 0.0,
         "spread": float(v.max() - v.min()), "last": float(v[-1])}
    return {"mean": float(np.mean(v))}, q


@plugin("face_tracker")
def face_tracker(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """A face tracker running in the browser (MediaPipe Face Landmarker), 10 rows/s:
    [face present, jaw open 0..1, face x -1..1, camera blocked]. Lip motion = spread of jaw opening while a face is
    seen. If the camera itself is blocked the tracker cannot see, so its quality says so (it is not 'no face')."""
    d = np.asarray(w.samples, dtype=np.float64)
    names = ("present", "lip", "mouth", "face_x")
    if d.ndim != 2 or len(d) < 3:
        return dict.fromkeys(names, NAN), {"present": 0.0}
    seen = d[:, 0] > 0.5
    q = {"present": 1.0, "blocked": float(np.mean(d[:, 3]) >= 0.5),
         "stuck": float(np.mean(np.all(np.diff(d, axis=0) == 0, axis=1))) if seen.all() else 0.0}
    jaw = d[seen, 1]
    return ({"present": float(seen.mean()),
             "lip": float(np.percentile(jaw, 90) - np.percentile(jaw, 10)) if len(jaw) >= 3 else 0.0,
             "mouth": float(jaw.mean()) if len(jaw) else 0.0,
             "face_x": float(d[seen, 2].mean()) if seen.any() else NAN}, q)


@plugin("thermal_image")
def thermal_image(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    fr = w.frames
    if fr is None or len(fr) == 0:
        return {"hotspot": NAN, "body": NAN}, {"present": 0.0}
    img = np.mean(fr, axis=0)
    k = np.ones((3, 3)) / 9.0
    sm = signal.convolve2d(img, k, mode="valid")
    hotspot = float(sm.max())
    h, wd = img.shape
    body = float(np.median(img[h // 3: 2 * h // 3, wd // 5: 3 * wd // 5]))
    frozen = float(np.mean([np.array_equal(fr[i], fr[i - 1]) for i in range(1, len(fr))])) if len(fr) > 1 else 0.0
    q = {"present": 1.0, "contrast": float(img.std()), "stuck": frozen}
    return {"hotspot": hotspot, "body": body}, q


_FEATURE_NAMES: dict[str, frozenset[str]] = {}


def feature_names(modality: str) -> frozenset[str]:
    """The features a plugin produces. Every plugin returns its full set even for an empty window, so this asks it."""
    if modality not in _FEATURE_NAMES:
        empty = Window("probe", 0.0, 1.0, 0.0, np.zeros(0), np.zeros(0), np.zeros((0, 1, 1)))
        _FEATURE_NAMES[modality] = frozenset(REGISTRY[modality](empty, {})[0])
    return _FEATURE_NAMES[modality]


def extract(modality: str, w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    if modality not in REGISTRY:
        raise KeyError(f"No feature plugin for modality '{modality}'. Known: {sorted(REGISTRY)}")
    return REGISTRY[modality](w, cfg)


# Register the wearable plugins (camera, imu, mic_array). Imported last: it uses the names defined above.
from . import wearable  # noqa: E402, F401
