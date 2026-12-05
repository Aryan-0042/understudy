"""A fake phone for tests and demos without a phone: the AR-glasses twin's sensors, re-encoded exactly as the phone
page sends them (wire format in understudy.ingest.live).

To make calibration prove something, the twin's yaw is put on a phone axis of our choosing with a chosen sign, and
the camera is resampled to a different width (the twin's 90° HFOV must then be recovered from data alone).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from ..ingest.live import G, encode
from ..profiles import load_profile


def twin_messages(seconds: float, seed: int = 5, yaw_axis: int = 2, yaw_sign: float = -1.0, pitch_axis: int = 0,
                  size: tuple[int, int] = (120, 160), dt: float = 0.25, clock_ms: float = 7300.0,
                  covered_from: float | None = None, webcam: bool = False,
                  muted_from: float | None = None, conversation: bool = False) -> Iterator[tuple[float, list[bytes]]]:
    """Yield (twin time, messages produced during the last dt) like a phone streaming in real time.

    webcam=True: a laptop instead (no gyro), plus face-tracker rows as the browser would send them. The twin's
    conversation partner stands in for the person at the webcam: face present when the partner is in view, jaw opening
    follows the voice envelope (plus tracker noise). muted_from: the microphone sends zeros from then on."""
    from . import make_twin, segments_from, training_script
    prof = load_profile(Path(__file__).resolve().parents[2] / "profiles" / "ar-glasses-twin.yaml")
    script = (segments_from(prof, [{"duration": 600, "state": "CONVERSATION", "intensity": 0.6}]) if conversation
              else training_script(prof, np.random.default_rng(seed)))
    twin = make_twin(prof, script, seed=seed, loop=True)
    roll_axis = ({0, 1, 2} - {yaw_axis, pitch_axis}).pop()
    noise = np.random.default_rng(seed + 1)
    t = 0.0
    while t < seconds:
        msgs = []
        packets = twin.step(dt)
        seen = bool(twin.truth().partner_in_view) if webcam else False
        for p in packets:
            if p.sensor == "cam":
                for fr, tf in zip(p.data, p.times, strict=True):
                    img = zoom(fr.astype(np.float32), (size[0] / fr.shape[0], size[1] / fr.shape[1]), order=1)
                    if covered_from is not None and tf >= covered_from:
                        img = 14.0 + noise.normal(0, 1.5, img.shape)   # a finger over the lens: dark, flat, noisy
                    msgs.append(encode("cam", clock_ms + tf * 1000, np.clip(img, 0, 255).astype(np.uint8)))
                    if webcam:
                        covered = covered_from is not None and tf >= covered_from
                        present = seen and not covered
                        jaw = float(twin._envelope(np.array([tf]))[0]) * 0.6 + noise.normal(0, 0.02) if present else 0.0
                        row = np.array([[float(present), max(0.0, jaw), 0.0, float(covered)]], np.float32)
                        msgs.append(encode("face", clock_ms + tf * 1000, row, rate=10.0))
            elif p.sensor == "imu" and webcam:
                continue
            elif p.sensor == "imu":
                d = p.data[::2].astype(np.float64)            # 200 Hz -> 100 Hz, like a phone
                raw = np.zeros((len(d), 6), np.float32)
                raw[:, yaw_axis] = d[:, 0] * yaw_sign
                raw[:, pitch_axis] = d[:, 1]
                raw[:, roll_axis] = d[:, 2]
                raw[:, 3:6] = d[:, 3:6] * G
                msgs.append(encode("imu", clock_ms + p.t0 * 1000, raw, rate=100.0))
            elif p.sensor == "mics":
                x = p.data[:, 0]
                if muted_from is not None and p.t0 >= muted_from:
                    x = np.zeros_like(x)                      # a muted microphone track delivers digital silence
                msgs.append(encode("mic", clock_ms + p.t0 * 1000, x, rate=16000.0))
        t += dt
        yield t, msgs
