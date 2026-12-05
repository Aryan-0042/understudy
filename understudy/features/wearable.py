"""Feature plugins for wearable sensors: head camera, IMU, microphone array.

camera     optical flow (phase correlation between consecutive frames) -> view turn rate and vertical bob;
           face detection by normalised cross-correlation with the known face template (render-aware: it detects
           the twin's own avatar, it is not a general face detector); lip motion = how much the mouth region
           changes across frames; blocked / frozen checks.
imu        gyro yaw/pitch rate, vertical-accel bob, step cadence (dominant 1-3 Hz component).
mic_array  sound level (dB SPL), voice activity (share of 20 ms frames well above the window's noise floor),
           direction of arrival from GCC-PHAT between the two temple mics, high-frequency share, clipping.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal

from . import NAN, Window, plugin

C_SOUND = 343.0
P_FS, P_REF = 20.0, 20e-6


# ---- camera --------------------------------------------------------------------------------------------
def _phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Translation (dx, dy) in px that maps frame a onto frame b, and the peak sharpness."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.rfft2(a * win), np.fft.rfft2(b * win)
    R = B * np.conj(A)
    r = np.fft.irfft2(R / (np.abs(R) + 1e-9), s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    peak = float(r[iy, ix])

    def sub(arr: np.ndarray, i: int) -> float:
        n = len(arr)
        y0, y1, y2 = arr[(i - 1) % n], arr[i], arr[(i + 1) % n]
        den = y0 - 2 * y1 + y2
        return 0.0 if abs(den) < 1e-12 else 0.5 * (y0 - y2) / den

    dy = iy + sub(r[:, ix], iy)
    dx = ix + sub(r[iy, :], ix)
    if dy > a.shape[0] / 2:
        dy -= a.shape[0]
    if dx > a.shape[1] / 2:
        dx -= a.shape[1]
    return float(dx), float(dy), peak


def _trimmed_mean(x: list[float], cut: float = 0.15) -> float:
    a = np.sort(np.asarray(x, dtype=np.float64))
    k = int(len(a) * cut)
    return float(a[k: len(a) - k].mean()) if len(a) > 2 * k else float(a.mean())


@lru_cache(maxsize=4)
def _template(kind: str) -> tuple[np.ndarray, np.ndarray]:
    from ..sim.glasses import avatar_sprite
    img, alpha = avatar_sprite(0.0)
    return img.astype(np.float64), alpha.astype(np.float64)


def _ncc_peak(img: np.ndarray, tmpl: np.ndarray, mask: np.ndarray) -> tuple[float, int, int]:
    """Masked normalised cross-correlation; returns (score, row, col) of the best match (top-left corner)."""
    m = mask / mask.sum()
    t = (tmpl - (tmpl * m).sum()) * mask
    t /= math.sqrt((t ** 2).sum()) + 1e-9
    num = signal.fftconvolve(img, t[::-1, ::-1], mode="valid")
    s1 = signal.fftconvolve(img, mask[::-1, ::-1], mode="valid")
    s2 = signal.fftconvolve(img ** 2, mask[::-1, ::-1], mode="valid")
    n = mask.sum()
    var = np.maximum(s2 - s1 ** 2 / n, 1e-6)
    ncc = num / np.sqrt(var)
    r, c = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    return float(ncc[r, c]), int(r), int(c)


@plugin("camera")
def camera(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    fr = w.frames
    names = ("flow_yaw", "flow_pitch", "bob", "face", "face_angle", "lip", "brightness")
    if fr is None or len(fr) == 0:
        return dict.fromkeys(names, NAN), {"present": 0.0}
    f = fr.astype(np.float64)
    last = f[-1]
    contrast = float(last.std())
    frozen = float(np.mean([np.array_equal(fr[i], fr[i - 1]) for i in range(1, len(fr))])) if len(fr) > 1 else 0.0
    min_contrast = float(cfg.get("blocked_contrast", 4.0))   # a covered lens gives a flat image
    q = {"present": 1.0, "contrast": contrast, "stuck": frozen, "blocked": float(contrast < min_contrast)}
    hfov = float(cfg.get("hfov_deg", 90.0))
    focal = (last.shape[1] / 2) / math.tan(math.radians(hfov / 2))
    deg_per_px = math.degrees(1.0 / focal)
    vals: dict[str, float] = {"brightness": float(last.mean())}
    if len(fr) >= 2 and w.times is not None and contrast >= min_contrast:
        ds = int(cfg.get("flow_downsample", 2))
        small = f[:, ::ds, ::ds]
        dxs, dys = [], []
        for i in range(1, len(small)):
            dx, dy, peak = _phase_shift(small[i - 1], small[i])
            if peak < 0.1:          # no clear match (heavy blur, scene change): skip this pair
                continue
            dt = float(w.times[i] - w.times[i - 1]) or 1 / 15
            dxs.append(dx * ds / dt)
            dys.append(dy * ds / dt)
        # Turning right moves the scene left in the image: yaw rate = -dx.
        # Trimmed mean (not median): the gyro reports the mean rate over the same second, and the two must match
        # even while the turn rate changes within the window (a glance).
        if dxs:
            vals["flow_yaw"] = float(-_trimmed_mean(dxs, 0.1) * deg_per_px)
            vals["flow_pitch"] = float(_trimmed_mean(dys, 0.1) * deg_per_px)
            vals["bob"] = float(np.std(dys) * deg_per_px)
        else:
            vals.update(flow_yaw=NAN, flow_pitch=NAN, bob=NAN)
    else:
        vals.update(flow_yaw=NAN, flow_pitch=NAN, bob=NAN)
    # face: the twin's avatar template, matched on the last frame; lips tracked across the window.
    # Real cameras (phone) have no known template: face features are not computed.
    if cfg.get("face_template", "avatar") in (None, "none"):
        vals.update(face=NAN, face_angle=NAN, lip=NAN)
        return vals, q
    tmpl, mask = _template(str(cfg.get("face_template", "avatar")))
    if contrast >= min_contrast and last.shape[0] > tmpl.shape[0] and last.shape[1] > tmpl.shape[1]:
        score, r, c = _ncc_peak(last, tmpl, mask)
        vals["face"] = float(np.clip((score - 0.82) / 0.12, 0.0, 1.0))   # in view >= 0.96, scene <= 0.81 (measured)
        cx = c + tmpl.shape[1] / 2 - (last.shape[1] - 1) / 2
        vals["face_angle"] = float(math.degrees(math.atan(cx / focal))) if vals["face"] > 0.5 else NAN
        if vals["face"] > 0.5 and len(f) >= 3:
            # Per frame: re-find the face near its last position, then measure how much darker the mouth is than
            # the cheeks (robust to lighting and blur). Lip motion = spread of that darkness across the window.
            dark = []
            for fi in f:
                r0, c0 = max(0, r - 8), max(0, c - 8)
                s_, rr, cc = _ncc_peak(fi[r0: r + tmpl.shape[0] + 8, c0: c + tmpl.shape[1] + 8], tmpl, mask)
                if s_ < 0.9:
                    continue
                rr, cc = rr + r0, cc + c0
                mouth = fi[rr + 22: rr + 29, cc + 9: cc + 17].mean()
                cheek = fi[rr + 19: rr + 22, cc + 6: cc + 20].mean()
                dark.append(float(cheek - mouth))
            vals["lip"] = float(np.percentile(dark, 90) - np.percentile(dark, 10)) if len(dark) >= 3 else NAN
        else:
            vals["lip"] = 0.0 if vals["face"] <= 0.5 else NAN
    else:
        vals.update(face=NAN, face_angle=NAN, lip=NAN)
    return vals, q


# ---- IMU -------------------------------------------------------------------------------------------------
@plugin("imu")
def imu(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    d = np.asarray(w.samples, dtype=np.float64)
    if d.ndim != 2 or len(d) < 8:
        return {"yaw_rate": NAN, "pitch_rate": NAN, "bob": NAN, "cadence": NAN}, {"present": 0.0}
    stuck = float(np.mean(np.all(np.diff(d, axis=0) == 0, axis=1)))
    sat = float(np.mean(np.abs(d[:, :3]) >= float(cfg.get("gyro_range_dps", 2000)) * 0.999))
    az = d[:, 3] - d[:, 3].mean()
    fs = w.rate or 200.0
    spec = np.abs(np.fft.rfft(az * np.hanning(len(az)))) ** 2
    freqs = np.fft.rfftfreq(len(az), 1 / fs)
    band = (freqs >= 1.0) & (freqs <= 3.0)
    bob = float(az.std())
    cadence = float(freqs[band][np.argmax(spec[band])]) if band.any() and bob > 0.01 else 0.0
    # Turn rates over the last `rate_window_s` only, so they cover the same time span as the camera's optical flow.
    m = max(2, int(float(cfg.get("rate_window_s", 1.0)) * fs))
    return ({"yaw_rate": float(d[-m:, 0].mean()), "pitch_rate": float(d[-m:, 1].mean()), "bob": bob, "cadence": cadence},
            {"present": 1.0, "stuck": stuck, "saturation": sat})


# ---- microphone array --------------------------------------------------------------------------------------
def _doa(x0: np.ndarray, x1: np.ndarray, fs: float, spacing: float) -> float:
    """Direction of arrival (degrees, + = right) from two mics, GCC-PHAT with 8x interpolation."""
    n = 1 << (len(x0) * 2 - 1).bit_length()
    X0, X1 = np.fft.rfft(x0, n), np.fft.rfft(x1, n)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    R = X0 * np.conj(X1)
    R[(freqs < 300) | (freqs > 3000)] = 0
    if not np.any(R):
        return NAN
    cc = np.fft.irfft(R / (np.abs(R) + 1e-12), n * 8)
    max_lag = int(spacing / C_SOUND * fs * 8) + 2
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    lag = (int(np.argmax(cc)) - max_lag) / (fs * 8)                # >0: mic 0 (left) hears it later
    return float(math.degrees(math.asin(np.clip(lag * C_SOUND / spacing, -1, 1))))

@plugin("mic_array")
def mic_array(w: Window, cfg: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    d = np.asarray(w.samples, dtype=np.float64)
    names = ("level_db", "vad", "doa", "doa_rate", "hf_ratio")
    if d.ndim != 2 or len(d) < 512:
        return dict.fromkeys(names, NAN), {"present": 0.0}
    fs = w.rate or 16000.0
    stuck = float(np.mean(np.all(np.diff(d[-200:], axis=0) == 0, axis=1)))
    clip = float(np.mean(np.abs(d) >= 0.999))
    mono = d.mean(axis=1)
    rms = float(np.sqrt(np.mean(mono ** 2)))
    level = 20 * math.log10(max(rms * P_FS, 1e-12) / P_REF)
    # voice activity: speech band (200-3000 Hz) frame energies vs the window's noise floor
    b, a = signal.butter(2, [200, 3000], btype="band", fs=fs)
    sb = signal.lfilter(b, a, mono)
    hop = int(0.02 * fs)
    fe = np.array([np.mean(sb[i: i + hop] ** 2) for i in range(0, len(sb) - hop, hop)])
    floor = float(np.percentile(fe, 10)) + 1e-30
    vad = float(np.mean(fe > 4.0 * floor))
    # direction of arrival from the two temple mics (GCC-PHAT), only when there is voice to localise
    spacing = float(cfg.get("temple_spacing_m", 0.14))
    stereo = d.shape[1] >= 2                 # a phone's single mic: level and voice activity only
    doa = _doa(d[:, 0], d[:, 1], fs, spacing) if vad > 0.25 and stereo else NAN
    # How fast the voice's direction moves: a third, independent witness of head rotation (the partner stays put,
    # so if the head turns right at r °/s, the voice swings left at about r °/s). Only while someone is speaking.
    doa_rate = NAN
    half = len(d) // 2
    if vad > 0.4 and stereo:
        a = _doa(d[:half, 0], d[:half, 1], fs, spacing)
        b = _doa(d[half:, 0], d[half:, 1], fs, spacing)
        if math.isfinite(a) and math.isfinite(b):
            doa_rate = (b - a) / (half / fs)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / fs)
    hf = float(spec[freqs > 2000].sum() / (spec.sum() + 1e-30))
    return ({"level_db": level, "vad": vad, "doa": doa, "doa_rate": doa_rate, "hf_ratio": hf},
            {"present": 1.0, "stuck": stuck, "clip": clip})
