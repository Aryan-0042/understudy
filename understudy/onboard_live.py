"""Onboarding a live phone from a short recording of its own sensors.

The user holds the phone like a camera for about 90 s: still for a few seconds, pans slowly left and right, tilts,
maybe walks a few steps and talks. From that one recording:

  1. Axes and lens. A phone reports rotation in its own axes, and which one means "turning left/right" depends on how
     it is held. The gyro axis that best matches the camera's horizontal optical flow is yaw; its sign follows; the
     slope gives the camera's effective horizontal field of view (no datasheet needed).
  2. Rows. The recording is replayed through the runtime feature path with that frame and lens applied.
  3. Labels. Each window is labelled STILL / HANDHELD / WALKING from the motion itself (rules below, not a model).
  4. Bundle. 10-second blocks are dealt into train / calibrate / test (pattern train, calibrate, train, calibrate,
     test), so history never crosses a block and the test blocks are never used for fitting. Calibration gets 40%:
     with a short recording, too few calibration scores would make the intervals unreliable.
  5. Alarm limits from the running engine over the recording (no faults), as for SKAB.

It is a small sample and the report says so. Everything is written to artifacts/phone-live/.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .buffers import SensorBuffer
from .contracts import Packet
from .features import extract
from .ingest.live import PhoneFrame, Recording
from .profiles import Profile, load_profile
from .train import Bundle, fit_bundle

ROOT = Path(__file__).resolve().parent.parent
BASE_PROFILE = ROOT / "profiles" / "phone-live.yaml"
OUT = ROOT / "artifacts" / "phone-live"
LIVE_DEVICES = ("phone-live", "webcam-live")    # calibrated per machine from their own recordings
IDENTITY = PhoneFrame(yaw_axis=0, yaw_sign=1.0, pitch_axis=1, pitch_sign=1.0)
BLOCK_S = 10.0


class CalibrationError(ValueError):
    """The recording cannot calibrate the phone; the message says what to do differently."""


def remap(rec: Recording, frame: PhoneFrame) -> Recording:
    """Recording made with the IDENTITY frame -> the same packets in the calibrated body frame."""
    out = Recording(limit_s=rec.limit_s, step_t=list(rec.step_t))
    roll = ({0, 1, 2} - {frame.yaw_axis, frame.pitch_axis}).pop()
    for s, p in zip(rec.steps, rec.packets, strict=True):
        if p.sensor == "imu":
            d = p.data
            nd = np.column_stack([d[:, frame.yaw_axis] * frame.yaw_sign, d[:, frame.pitch_axis] * frame.pitch_sign,
                                  d[:, roll], d[:, 3], d[:, 4], d[:, 5]]).astype(np.float32)
            p = Packet(p.sensor, p.t0, p.rate, nd, p.times)
        out.steps.append(s)
        out.packets.append(p)
    return out


def _walk(prof: Profile, rec: Recording, every: int, fn: Any) -> list[Any]:
    """Push the recording through sensor buffers step by step; call fn(t, bufs) every `every` steps."""
    bufs = {s.id: SensorBuffer(s) for s in prof.sensors}
    dt = 1.0 / prof.tick_hz
    by: dict[int, list[Packet]] = {}
    for s, p in zip(rec.steps, rec.packets, strict=True):
        by.setdefault(s, []).append(p)
    last = max(rec.steps) if rec.steps else -1
    out = []
    for i in range(last + 1):
        for p in by.get(i, []):
            if p.sensor in bufs:
                bufs[p.sensor].push(p)
        t = rec.step_t[i] if i < len(rec.step_t) else (i + 1) * dt   # the clock the recording was made with
        if i % every == 0 and t >= 2.5:
            out.append(fn(t, bufs))
    return out


def fit_axes(prof: Profile, rec: Recording) -> dict[str, Any]:
    """Which raw gyro axis is yaw (and pitch), with signs; effective camera HFOV from the flow-vs-gyro slope."""
    cam, imu = prof.sensor("cam"), prof.sensor("imu")

    def row(t: float, bufs: dict[str, SensorBuffer]) -> tuple[float, float, list[float]]:
        v, _ = extract("camera", bufs["cam"].window(t), cam.config)
        w = bufs["imu"].window(t)
        d = np.asarray(w.samples, dtype=np.float64)
        m = max(2, int(float(imu.config.get("rate_window_s", 1.0)) * (w.rate or 100.0)))
        g = d[-m:, :3].mean(axis=0).tolist() if d.ndim == 2 and len(d) >= 8 else [math.nan] * 3
        return v.get("flow_yaw", math.nan), v.get("flow_pitch", math.nan), g

    rows = _walk(prof, rec, 2, row)
    fy = np.asarray([r[0] for r in rows])
    fp = np.asarray([r[1] for r in rows])
    G = np.asarray([r[2] for r in rows])
    ok = np.isfinite(fy) & np.all(np.isfinite(G), axis=1) & (np.abs(fy) < 250)
    if ok.sum() < 40:
        raise CalibrationError(f"Only {int(ok.sum())} usable camera+gyro windows. Keep the camera uncovered, point it at "
                               "a scene with some detail (not a blank wall), and record for longer.")
    x, Gk = fy[ok], G[ok]
    corr = [float(np.corrcoef(x, Gk[:, a])[0, 1]) if Gk[:, a].std() > 1e-6 else 0.0 for a in range(3)]
    a = int(np.argmax(np.abs(corr)))
    if Gk[:, a].std() < 4.0:
        raise CalibrationError(f"Too little turning (gyro spread {Gk[:, a].std():.1f} °/s). Pan the phone slowly left "
                               "and right a few times during the recording.")
    if abs(corr[a]) < 0.6:
        raise CalibrationError(f"Camera motion and gyro agree poorly (best correlation {abs(corr[a]):.2f}). Pan "
                               "slowly (fast pans blur the image) and avoid pointing at moving people or screens.")
    k = float(np.sum(x * Gk[:, a]) / np.sum(x * x))          # gyro ~ k * flow (through the origin)
    hfov0 = float(cam.config.get("hfov_deg", 65.0))
    hfov = math.degrees(2 * math.atan(abs(k) * math.tan(math.radians(hfov0 / 2))))
    resid = Gk[:, a] - k * x
    # pitch: best of the other two axes against vertical flow (only used for pitch_rate)
    others = [b for b in range(3) if b != a]
    okp = ok & np.isfinite(fp)
    pc = [float(np.corrcoef(fp[okp], G[okp, b])[0, 1]) if okp.sum() > 10 and G[okp, b].std() > 1e-6 else 0.0
          for b in others]
    bi = int(np.argmax(np.abs(pc)))
    pitch_axis, pitch_sign = others[bi], (1.0 if pc[bi] >= 0 else -1.0)
    if abs(pc[bi]) < 0.3:
        pitch_sign = 1.0
    return {"yaw_axis": a, "yaw_sign": 1.0 if k > 0 else -1.0, "pitch_axis": pitch_axis, "pitch_sign": pitch_sign,
            "correlation": [round(c, 3) for c in corr], "pitch_correlation": round(abs(pc[bi]), 3),
            "slope": round(k, 4), "hfov_deg": round(hfov, 1), "hfov_assumed_deg": hfov0,
            "residual_rms_dps": round(float(np.sqrt(np.mean(resid ** 2))), 2), "windows": int(ok.sum()),
            "gyro_spread_dps": round(float(Gk[:, a].std()), 1),
            "frame_size": list(next(p.data.shape[1:] for p in rec.packets if p.sensor == "cam"))}


def label_state(r: dict[str, Any]) -> str:
    """Rule-based condition label from the phone's own motion (documented, not learned)."""
    bob, cad, yaw = r.get("imu.bob", math.nan), r.get("imu.cadence", math.nan), r.get("imu.yaw_rate", math.nan)
    if math.isfinite(bob) and bob > 0.06 and math.isfinite(cad) and 1.4 <= cad <= 2.6:
        return "WALKING"
    if math.isfinite(bob) and bob < 0.012 and math.isfinite(yaw) and abs(yaw) < 3.0:
        return "STILL"
    return "HANDHELD"


def label_face(r: dict[str, Any]) -> str:
    """Rule-based label for the webcam device: a face in view and voice -> TALKING; a face, no voice -> LISTENING;
    no face -> AWAY. Documented rules, not ground truth."""
    seen, vad = r.get("face.present", math.nan), r.get("mics.vad", math.nan)
    if not (math.isfinite(seen) and seen > 0.5):
        return "AWAY"
    return "TALKING" if math.isfinite(vad) and vad > 0.3 else "LISTENING"


def rows_from(prof: Profile, rec: Recording) -> list[dict[str, Any]]:
    labeler = label_state if any(s.id == "imu" for s in prof.sensors) else label_face
    def row(t: float, bufs: dict[str, SensorBuffer]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s in prof.sensors:
            v, _ = extract(s.modality, bufs[s.id].window(t), s.config)
            for k, val in v.items():
                out[f"{s.id}.{k}"] = val if math.isfinite(val) else math.nan
        out["_t"] = t
        block = int(t // BLOCK_S)
        out["_session"] = block
        out["_split"] = ("train", "cal", "train", "cal", "test")[block % 5]
        out["_state"] = labeler(out)
        return out
    return _walk(prof, rec, 2, row)


def calibrated_profile_dict(fit: dict[str, Any] | None, seconds: float, base: Path = BASE_PROFILE) -> dict[str, Any]:
    raw = yaml.safe_load(base.read_text(encoding="utf-8"))
    raw["device"]["note"] = (f"Real sensors, streamed from the browser. Calibrated from a {seconds:.0f} s recording "
                             "of this device.")
    if fit is None:
        return raw
    for s in raw["sensors"]:
        if s["id"] == "cam":
            s["config"]["hfov_deg"] = fit["hfov_deg"]
            w, h = fit["frame_size"][1], fit["frame_size"][0]
            s["spec"] = f"{w}x{h} grayscale from the browser; effective HFOV {fit['hfov_deg']}° (calibrated)"
        if s["id"] == "imu":
            s["config"]["phone_frame"] = {k: fit[k] for k in ("yaw_axis", "yaw_sign", "pitch_axis", "pitch_sign")}
    return raw


def onboard_phone(rec: Recording, out_dir: str | Path = OUT, seed: int = 7, log: Any = print,
                  device: str = "phone-live") -> dict[str, Any]:
    """Calibrate a live device from its own recording (phone: also axes and lens; webcam: models only).

    Everything is built in a scratch folder and moved into out_dir only when the whole calibration has succeeded, so a
    recording that fails (too short, one kind of motion, ...) never leaves a new profile next to an old model."""
    out_dir = Path(out_dir)
    stage = out_dir.parent / f".{out_dir.name}.staging"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        report = _calibrate_into(rec, stage, seed, log, device)
        out_dir.mkdir(parents=True, exist_ok=True)
        # the model first, the profile and report last: a reader that sees the new profile also sees the new model
        for name in ("bundle.pkl", "manifest.json", "profile.yaml", "calibration.json"):
            os.replace(stage / name, out_dir / name)
        return report
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _calibrate_into(rec: Recording, out_dir: Path, seed: int, log: Any, device: str) -> dict[str, Any]:
    t0 = time.time()
    base_path = ROOT / "profiles" / f"{device}.yaml"
    base = load_profile(base_path)
    if rec.step_t:
        seconds = rec.step_t[-1]                       # recorded with a real clock
    else:
        seconds = (max(rec.steps) + 1) / base.tick_hz if rec.steps else 0.0
    if seconds < 45:
        raise CalibrationError(f"Recording is {seconds:.0f} s; at least 45 s is needed.")
    have = {p.sensor for p in rec.packets}
    missing = [s for s in base.sensor_ids if s not in have]
    if missing:
        hints = {"imu": " The motion sensors need a phone (laptops have no gyro) and, on iPhone, the motion permission.",
                 "face": " The face tracker runs in the browser; open the page with face tracking on (…/face)."}
        raise CalibrationError(f"No data from {', '.join(missing)} during the recording."
                               + "".join(hints.get(m, "") for m in missing))
    has_imu = "imu" in base.sensor_ids
    fit = None
    if has_imu:
        log(f"[1/5] Axes and lens from {seconds:.0f} s of camera + gyro ...")
        fit = fit_axes(base, rec)
        log(f"      yaw = gyro axis {fit['yaw_axis']} (sign {fit['yaw_sign']:+.0f}), correlation {fit['correlation']}, "
            f"effective HFOV {fit['hfov_deg']}° (assumed {fit['hfov_assumed_deg']}°), residual {fit['residual_rms_dps']} °/s")
    else:
        log(f"[1/5] {seconds:.0f} s recorded (no gyro: no axis or lens fit) ...")
    prof_dict = calibrated_profile_dict(fit, seconds, base_path)
    prof_path = out_dir / "profile.yaml"
    prof_path.write_text("# Generated by understudy.onboard_live from a calibration recording of this phone.\n"
                         + yaml.safe_dump(prof_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
    prof = load_profile(prof_path)
    body = remap(rec, PhoneFrame.from_config(prof.sensor("imu").config)) if has_imu else rec

    log("[2/5] Rows through the runtime feature path, labelled from motion ...")
    rows = rows_from(prof, body)
    split = {k: [r for r in rows if r["_split"] == k] for k in ("train", "cal", "test")}
    counts = {k: {st: sum(r["_state"] == st for r in v) for st in prof.states} for k, v in split.items()}
    present = [st for st in prof.states if counts["train"][st] >= 6]
    if len(present) < 2:
        raise CalibrationError(
            "The recording shows only one kind of motion. Hold the phone still for 5–10 s at some point, and move it at "
            "another." if has_imu else
            "The recording shows only one situation. Talk for a while, stay quiet for a while, and step out of view once.")
    prof.states = present
    for k in ("train", "cal", "test"):
        split[k] = [r for r in split[k] if r["_state"] in present]
    log(f"      rows train {len(split['train'])}, calibrate {len(split['cal'])}, test {len(split['test'])}; "
        f"states {counts['train']}")

    log("[3/5] Fitting the bundle ...")
    bundle = fit_bundle(prof, split["train"], split["cal"], seed=seed, cfg={}, log=lambda *a, **k: None,
                        k_train=5, k_cal=8,
                        note=f"LIVE PHONE, calibrated from a {seconds:.0f} s recording. Small sample: intervals are "
                             "wide and metrics are indicative only.")
    # The classifier was fitted on the states present; keep the profile consistent with it.
    prof_dict["states"] = present
    prof_path.write_text("# Generated by understudy.onboard_live from a calibration recording of this phone.\n"
                         + yaml.safe_dump(prof_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")

    log("[4/5] Alarm limits from the running engine over the recording (no faults) ...")
    health = calibrate_on_recording(prof, bundle, body)
    bundle.save(out_dir)

    log("[5/5] Check on the test blocks ...")
    from .onboard import inferability
    inf = inferability(bundle, prof, split["test"]) if len(split["test"]) >= 8 else []
    report = {"schema": "understudy.phone-calibration/1", "created_unix": int(time.time()),
              "device": device, "seconds_recorded": round(seconds, 1), "axes": fit, "states": counts,
              "states_used": present,
              "rows": {k: len(v) for k, v in split.items()}, "health": health,
              "checks": {sid: h.checks for sid, h in bundle.health.items()},
              "inferability_test_blocks": inf, "bundle_sha256": bundle.manifest["sha256"],
              "fit_seconds": round(time.time() - t0, 1),
              "notes": ["Labels are rules on the device's own data (onboard_live.label_state / label_face), not ground "
                        "truth.",
                        "Test blocks are 10 s blocks never used for fitting; with a short recording they are few, "
                        "so the numbers are indicative only.",
                        "Alarm limits come from the engine running over the whole recording without faults."]}
    (out_dir / "calibration.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"      done in {report['fit_seconds']} s; checks kept: {report['checks']}")
    return report


def calibrate_on_recording(prof: Profile, bundle: Bundle, rec: Recording, margin: float = 1.5) -> dict[str, Any]:
    from .ingest.live import PacketSource
    from .session import Session

    class _S(Session):
        mode, warmup_s = "LIVE", 0.0

        def source_spec(self) -> dict[str, Any]:
            return {"kind": "calibration"}

    before = {k: v.cusum_h for k, v in bundle.health.items()}
    for v in bundle.health.values():
        v.cusum_h = 1e12
    s = _S(prof, bundle, PacketSource(rec), seed=3, run_id="calibrate-health")
    S = {x.id: 0.0 for x in prof.sensors}
    smax = dict.fromkeys(S, 0.0)
    for _ in range(max(rec.steps) + 1):
        tick = s.step()
        if tick["t"] < 3.0:
            continue
        for h in tick["health"]:
            sid = h["sensor"]
            if h["quality"] <= 0.5 or h["state"] not in ("HEALTHY", "DEGRADED"):
                continue
            S[sid] = max(0.0, S[sid] + h["agreement_z"] - bundle.health[sid].cusum_k)
            smax[sid] = max(smax[sid], S[sid])
    out = {}
    for sid, v in bundle.health.items():
        v.cusum_h = float(max(before[sid], margin * smax[sid], 6.0))
        out[sid] = {"h_row_based": round(before[sid], 2), "engine_max_cusum": round(smax[sid], 2), "h": round(v.cusum_h, 2)}
    bundle.manifest["health_calibration"] = {"method": "engine over the calibration recording, no faults; "
                                                       "h = 1.5 x max CUSUM", "sensors": out}
    return out
