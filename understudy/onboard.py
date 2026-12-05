"""Onboarding a real machine from recorded data: CSV -> profile -> bundle -> readiness report.

The readiness report answers, on HELD-OUT sessions only:
  * Inferability map: if sensor X fails, how well can the others stand in? (nMAE, R², 90%-interval coverage)
  * Data sufficiency: how many minutes of history does the model need? (learning curve)
  * False alarms: run the full engine over held-out data with no injected faults; count sensor-failure alarms/hour.
  * Condition model: anomaly-label accuracy with all sensors, and with each sensor removed.

    uv run python -W ignore -m understudy.onboard skab
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import yaml

from .atomic import write_text
from .buffers import SensorBuffer
from .features import extract
from .ingest.tabular import Table, TableSource
from .profiles import Profile, load_profile
from .train import LGB_PARAMS, Bundle, fit_bundle

ROOT = Path(__file__).resolve().parent.parent


# ---- 1. profile generation ----------------------------------------------------------------------------------
def max_identical_run(v: np.ndarray, t: np.ndarray, max_gap_s: float = 5.0) -> float:
    """Longest stretch (seconds) of exactly repeated, contiguous values in clean data.
    A recording gap (no rows for > max_gap_s) ends a run: silence is not a repeated value."""
    best, start = 0.0, 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[start] or t[i] - t[i - 1] > max_gap_s:
            best = max(best, float(t[i - 1] - t[start]))
            start = i
    return best


def make_profile(name: str, title: str, sensors: list[dict[str, Any]], tables: list[Table], states: list[str],
                 tick_hz: float = 1.0, provenance: str = "") -> dict[str, Any]:
    """Build a profile dict for scalar sensors. Stuck limits come from the clean data's own longest repeat run."""
    out_s, out_q = [], []
    for s in sensors:
        runs = [max_identical_run(tb.cols[s["column"]], tb.t) for tb in tables]
        stuck_after = round(2.0 * max(runs) + 5.0, 1)
        out_s.append({"id": s["id"], "label": s["label"], "modality": "scalar", "window_s": 3.0, "timeout_s": 3.5,
                      "config": {"column": s["column"], "stuck_after_s": stuck_after,
                                 "longest_clean_repeat_s": round(max(runs), 1)},
                      "spec": s.get("spec", "")})
        out_q.append({"id": s["quantity"], "owner": s["id"], "feature": "mean", "unit": s["unit"], "label": s["qlabel"]})
    return {
        "profile": name, "device": {"kind": "recorded-machine", "label": title, "provenance": provenance},
        "tick_hz": tick_hz, "sensors": out_s, "quantities": out_q, "physics": [], "states": states,
        "faults": {s["id"]: ["dropout", "stuck", "drift", "noise", "spike"] for s in sensors},
        "ui": {"template": "machine"},
        "engine": {"crosscheck_normal_states": ["NORMAL"], "residual_baseline_tau_s": 600},
    }


# ---- 2. feature rows through the runtime path ------------------------------------------------------------
def collect_rows(profile: Profile, tables: list[Table], session_base: int = 0, warmup_s: float = 5.0
                 ) -> list[dict[str, Any]]:
    """Play each table through sensor buffers + feature plugins exactly as the engine will see it."""
    rows: list[dict[str, Any]] = []
    cols = {s.id: str(s.config["column"]) for s in profile.sensors}
    dt = 1.0 / profile.tick_hz
    for k, tb in enumerate(tables):
        src = TableSource([tb], cols, loop=False)
        bufs = {s.id: SensorBuffer(s) for s in profile.sensors}
        n = int(tb.duration / dt)
        for _ in range(n):
            for p in src.step(dt):
                bufs[p.sensor].push(p)
            if src.t < warmup_s:
                continue
            row: dict[str, Any] = {}
            for s in profile.sensors:
                v, _ = extract(s.modality, bufs[s.id].window(src.t), s.config)
                for key, val in v.items():
                    row[f"{s.id}.{key}"] = val if math.isfinite(val) else math.nan
            tr = src.truth()
            row["_t"], row["_state"], row["_session"], row["_name"] = src.t, tr["state"], session_base + k, tb.name
            rows.append(row)
    return rows


# ---- 3. readiness analysis --------------------------------------------------------------------------------
def _xy(rows: list[dict[str, Any]], in_cols: list[str], y_col: str) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray([[r.get(c, math.nan) for c in in_cols] + [math.nan, 999.0] for r in rows], dtype=np.float64)
    y = np.asarray([r.get(y_col, math.nan) for r in rows], dtype=np.float64)
    ok = np.isfinite(y)
    return X[ok], y[ok]


def inferability(bundle: Bundle, profile: Profile, test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for q in profile.quantities:
        qm = bundle.quantities[q.id]
        X, y = _xy(test_rows, qm.input_cols, f"{q.owner}.{q.feature}")
        lo = qm.boosters[0.05].predict(X)
        md = qm.boosters[0.5].predict(X)
        hi = qm.boosters[0.95].predict(X)
        lo, md, hi = np.minimum.reduce([lo, md, hi]), np.median(np.vstack([lo, md, hi]), axis=0), np.maximum.reduce([lo, md, hi])
        qcal, stratum, n_cal = qm.cal.quantile("ml|miss0|none", 0.1, ("ml|miss2+|none",))
        qcal = 0.0 if not math.isfinite(qcal) else qcal
        cover = float(np.mean((y >= lo - qcal) & (y <= hi + qcal)))
        width = float(np.median((hi + qcal) - (lo - qcal)))
        sd = float(np.std(y)) + 1e-12
        mae = float(np.mean(np.abs(md - y)))
        r2 = float(1 - np.mean((md - y) ** 2) / sd ** 2)
        # Baseline a naive system would use: the training mean (what "unknown" costs)
        prior_mae = float(np.mean(np.abs(qm.prior[0] - y)))
        verdict = ("good" if r2 >= 0.8 and cover >= 0.8 else "partial" if r2 >= 0.4 else "not inferable")
        out.append({"quantity": q.id, "sensor": q.owner, "label": q.label, "unit": q.unit, "n_test": int(len(y)),
                    "mae": round(mae, 5), "nmae": round(mae / sd, 3), "r2": round(r2, 3),
                    "coverage_90": round(cover, 3), "median_width": round(width, 5),
                    "mae_vs_prior": round(mae / (prior_mae + 1e-12), 3), "verdict": verdict,
                    "calibration": {"stratum": stratum, "n": n_cal}})
    return out


def learning_curve(profile: Profile, train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]],
                   minutes: list[float], seed: int = 7) -> dict[str, Any]:
    """Median model with all other sensors present, trained on the first m minutes of training sessions
    (sessions in a fixed shuffled order), scored on the same held-out sessions."""
    rng = np.random.default_rng(seed)
    order = list(dict.fromkeys(r["_session"] for r in train_rows))
    rng.shuffle(order)
    by_s: dict[int, list[dict[str, Any]]] = {}
    for r in train_rows:
        by_s.setdefault(r["_session"], []).append(r)
    total_min = len(train_rows) / 60.0
    curve: dict[str, list[dict[str, float]]] = {q.id: [] for q in profile.quantities}
    for m in [*(x for x in minutes if x < total_min), total_min]:
        need, sub = m * 60, []
        for s in order:
            take = by_s[s][: int(need - len(sub))]
            sub += take
            if len(sub) >= need:
                break
        for q in profile.quantities:
            in_cols = sorted(c for c in sub[0] if not c.startswith("_") and not c.startswith(q.owner + "."))
            X, y = _xy(sub, in_cols, f"{q.owner}.{q.feature}")
            Xt, yt = _xy(test_rows, in_cols, f"{q.owner}.{q.feature}")
            mdl = lgb.LGBMRegressor(objective="quantile", alpha=0.5, random_state=seed, **LGB_PARAMS)
            mdl.fit(X[:, :-2], y)
            p = mdl.booster_.predict(Xt[:, :-2])
            curve[q.id].append({"minutes": round(m, 1), "nmae": round(float(np.mean(np.abs(p - yt)) / (np.std(yt) + 1e-12)), 3)})
    enough = {}
    for qid, pts in curve.items():
        best = pts[-1]["nmae"]
        hit = next((p["minutes"] for p in pts if p["nmae"] <= best * 1.10 + 0.01), pts[-1]["minutes"])
        enough[qid] = hit
    return {"points": curve, "minutes_to_within_10pct": enough, "total_minutes": round(total_min, 1)}


def false_alarms(profile: Profile, bundle: Bundle, dataset: str, tables: list[str]) -> dict[str, Any]:
    """Run the real engine over held-out recordings with NO injected faults.

    A sensor going FAILED while the whole source is silent is a recording gap (the logger stopped), counted apart.
    Every other FAILED is a false alarm, split by reason, and by whether the dataset labels that moment as a
    machine anomaly (the hard case: the machine changed, not the sensor)."""
    from .session import TableSession
    s = TableSession(profile, bundle, dataset, tables, seed=1, run_id="readiness")
    duration = sum(tb.duration for tb in s.table_source.tables)
    alarms: dict[str, int] = {x.id: 0 for x in profile.sensors}
    by_reason: dict[str, int] = {}
    during_anomaly = gap_events = offline_episodes = 0
    paused_ticks = n = 0
    lat = []
    for _ in range(int(duration * profile.tick_hz)):
        tick = s.step()
        n += 1
        lat.append(tick["latency_ms"])
        paused_ticks += int(tick["source"]["crosscheck_paused"])
        for ev in tick["events"]:
            if ev["type"] == "source_offline":
                offline_episodes += 1
            if ev["type"] == "state_change" and ev["to"] == "FAILED":
                if not tick["source"]["online"]:
                    gap_events += 1
                    continue
                alarms[ev["sensor"]] += 1
                by_reason[ev["reason"]] = by_reason.get(ev["reason"], 0) + 1
                during_anomaly += int(tick.get("truth", {}).get("state") == "ANOMALY")
    hours = duration / 3600
    total = sum(alarms.values())
    return {"hours": round(hours, 2), "false_alarms": total, "per_hour": round(total / hours, 2),
            "by_sensor": alarms, "by_reason": by_reason, "during_labelled_anomaly": during_anomaly,
            "recording_gaps": {"episodes": offline_episodes, "sensor_events_absorbed": gap_events},
            "crosscheck_paused_share": round(paused_ticks / max(1, n), 3),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2)}


def detection(profile: Profile, bundle: Bundle, dataset: str, tables: list[str], kinds: list[tuple[str, float]],
              reps: int = 2, window_s: float = 120.0, seed: int = 11) -> dict[str, Any]:
    """Inject each fault kind into each sensor of held-out recordings at random moments; time to detection."""
    from .session import TableSession, dataset_tables
    rng = np.random.default_rng(seed)
    by_name = {tb.name: tb for tb in dataset_tables(dataset)}
    trials = []
    for sensor in profile.sensor_ids:
        for kind, sev in kinds:
            for _ in range(reps):
                name = str(rng.choice(tables))
                dur = by_name[name].duration
                t_inj = float(rng.uniform(60.0, max(61.0, min(400.0, dur - window_s - 10))))
                s = TableSession(profile, bundle, dataset, [name], seed=int(rng.integers(1e6)), run_id="det")
                while s.t < t_inj:
                    s.step()
                label = s.truth().get("state")
                s.inject(sensor, kind, severity=sev)
                t0, hit = s.t, None
                while s.t - t0 < window_s:
                    tick = s.step()
                    h = next(x for x in tick["health"] if x["sensor"] == sensor)
                    if h["state"] != "HEALTHY":
                        hit = round(s.t - t0, 2)
                        break
                trials.append({"sensor": sensor, "kind": kind, "severity": sev, "recording": name,
                               "machine_label": label, "detected_after_s": hit})
    summary: dict[str, Any] = {}
    for kind, _ in kinds:
        ts = [x for x in trials if x["kind"] == kind]
        got = [x["detected_after_s"] for x in ts if x["detected_after_s"] is not None]
        summary[kind] = {"trials": len(ts), "detected": len(got),
                         "median_s": round(float(np.median(got)), 2) if got else None}
    return {"window_s": window_s, "summary": summary, "trials": trials}


def calibrate_health_on_engine(profile: Profile, bundle: Bundle, dataset: str, tables: list[str],
                               margin: float = 1.5, log: Any = print) -> dict[str, Any]:
    """Set each sensor's CUSUM limit h from the RUNNING engine on calibration recordings (no faults injected).

    The row-based limits from fit_bundle cannot see what the live engine adds (isolation, the anomaly pause,
    window timing). Here alarms are disabled, the engine runs over the calibration recordings, the CUSUM each sensor
    would accumulate is recorded, and h = margin x its maximum. Test recordings are never used."""
    from .session import TableSession
    before = {k: v.cusum_h for k, v in bundle.health.items()}
    for v in bundle.health.values():
        v.cusum_h = 1e12
    s = TableSession(profile, bundle, dataset, tables, seed=3, run_id="calibrate-health")
    S = {x.id: 0.0 for x in profile.sensors}
    smax = dict.fromkeys(S, 0.0)
    for _ in range(int(sum(tb.duration for tb in s.table_source.tables) * profile.tick_hz)):
        tick = s.step()
        paused = tick["source"]["crosscheck_paused"]
        for h in tick["health"]:
            sid = h["sensor"]
            if paused or h["quality"] <= 0.5 or h["state"] not in ("HEALTHY", "DEGRADED"):
                continue
            S[sid] = max(0.0, S[sid] + h["agreement_z"] - bundle.health[sid].cusum_k)
            smax[sid] = max(smax[sid], S[sid])
    out = {}
    for sid, v in bundle.health.items():
        v.cusum_h = float(max(before[sid], margin * smax[sid], 6.0))
        out[sid] = {"h_row_based": round(before[sid], 2), "engine_max_cusum": round(smax[sid], 2), "h": round(v.cusum_h, 2)}
        log(f"      {sid:8s} row-based h={before[sid]:7.1f}   engine max CUSUM={smax[sid]:7.1f}   -> h={v.cusum_h:7.1f}")
    return out


def condition_accuracy(bundle: Bundle, profile: Profile, test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    sm = bundle.state
    cols = sm.cols
    X = np.asarray([[r.get(c, math.nan) for c in cols] for r in test_rows])
    y = np.asarray([sm.classes.index(r["_state"]) for r in test_rows])
    base = float(np.mean(np.argmax(sm.booster.predict(X), axis=1) == y))
    majority = float(max(np.mean(y == k) for k in range(len(sm.classes))))
    without = {}
    for s in profile.sensors:
        Xm = X.copy()
        for j, c in enumerate(cols):
            if c.startswith(s.id + "."):
                Xm[:, j] = math.nan
        without[s.id] = round(float(np.mean(np.argmax(sm.booster.predict(Xm), axis=1) == y)), 3)
    return {"accuracy_all": round(base, 3), "majority_baseline": round(majority, 3), "accuracy_without": without}


# ---- 4. SKAB recipe ----------------------------------------------------------------------------------------
SKAB_SENSORS = [
    {"id": "acc1", "column": "Accelerometer1RMS", "label": "Accelerometer 1 (RMS)", "quantity": "vib1.rms",
     "qlabel": "Vibration 1", "unit": "g"},
    {"id": "acc2", "column": "Accelerometer2RMS", "label": "Accelerometer 2 (RMS)", "quantity": "vib2.rms",
     "qlabel": "Vibration 2", "unit": "g"},
    {"id": "current", "column": "Current", "label": "Motor current", "quantity": "motor.current",
     "qlabel": "Motor current", "unit": "A"},
    {"id": "pressure", "column": "Pressure", "label": "Pressure after pump", "quantity": "loop.pressure",
     "qlabel": "Loop pressure", "unit": "bar"},
    {"id": "temp", "column": "Temperature", "label": "Motor body temperature", "quantity": "motor.temp",
     "qlabel": "Motor temperature", "unit": "°C"},
    {"id": "thermo", "column": "Thermocouple", "label": "Fluid thermocouple", "quantity": "fluid.temp",
     "qlabel": "Fluid temperature", "unit": "°C"},
    {"id": "voltage", "column": "Voltage", "label": "Motor voltage", "quantity": "motor.voltage",
     "qlabel": "Motor voltage", "unit": "V"},
    {"id": "flow", "column": "Volume Flow RateRMS", "label": "Flow meter", "quantity": "loop.flow",
     "qlabel": "Flow rate", "unit": "L/min"},
]

# Earlier evaluation runs, copied from their run logs, so the report shows how the numbers moved and why.
SEED_HISTORY = [
    {"run": 1, "false_alarms_per_hour": 9.75, "false_alarms_per_hour_no_pause": 21.93,
     "detected": {"dropout": "16/16", "stuck": "14/16", "drift": "12/16", "noise": "2/16"},
     "change": "First held-out run: anomaly-aware pause, source-offline status."},
    {"run": 2, "false_alarms_per_hour": 6.61, "false_alarms_per_hour_no_pause": 17.75,
     "detected": {"dropout": "16/16", "stuck": "14/16", "drift": "12/16", "noise": "14/16"},
     "change": "Alarm limits set by running the engine on calibration recordings. Injected faults sized by each "
               "sensor's training spread (run 1's noise fault was near zero on 1 Hz sensors, a test bug)."},
]

# Fixed, documented split by whole recording (never by row): train / calibrate / held-out test.
SKAB_SPLIT = {
    "train": ["anomaly-free/anomaly-free"] + [f"valve1/{i}" for i in range(0, 10)] + [f"other/{i}" for i in range(1, 9)],
    "cal": [f"valve1/{i}" for i in (10, 11, 12)] + [f"other/{i}" for i in (9, 10, 11)] + ["valve2/0"],
    "test": [f"valve1/{i}" for i in (13, 14, 15)] + [f"valve2/{i}" for i in (1, 2, 3)] + [f"other/{i}" for i in (12, 13, 14)],
}


def onboard_skab(out_dir: str | Path = ROOT / "artifacts" / "skab-pump", profile_path: str | Path = ROOT / "profiles" / "skab-pump.yaml",
                 seed: int = 7, log: Any = print, change_note: str = "") -> dict[str, Any]:
    from .session import dataset_tables
    t0 = time.time()
    tables = {tb.name: tb for tb in dataset_tables("skab")}
    split = {k: [tables[n] for n in v] for k, v in SKAB_SPLIT.items()}
    log(f"[1/7] SKAB: {sum(len(v) for v in split.values())} recordings · train {len(split['train'])}, "
        f"calibrate {len(split['cal'])}, held-out test {len(split['test'])}")
    prof_dict = make_profile(
        "skab-pump/1", "SKAB water-circulation testbed (recorded)", SKAB_SENSORS, split["train"], ["NORMAL", "ANOMALY"],
        provenance="REAL DATA: SKAB, Skoltech Anomaly Benchmark (GPL-3.0), github.com/waico/SKAB. Evaluation only; "
                   "fetched by scripts/get_skab.py, not redistributed.")
    write_text(profile_path, "# Generated by understudy.onboard from the SKAB training recordings. Do not edit by hand.\n"
               + yaml.safe_dump(prof_dict, sort_keys=False, allow_unicode=True))
    prof = load_profile(profile_path)
    for s in prof.sensors:
        log(f"      {s.id:8s} stuck after {s.config['stuck_after_s']:>5} s  (longest clean repeat {s.config['longest_clean_repeat_s']} s)")

    log("[2/7] Extracting features through the runtime path ...")
    rows = {k: collect_rows(prof, v, session_base=100 * i) for i, (k, v) in enumerate(split.items())}
    log(f"      rows: train {len(rows['train'])}, cal {len(rows['cal'])}, test {len(rows['test'])}")

    log("[3/7] Fitting the bundle (quantile models, conformal tables, condition model, health thresholds) ...")
    bundle = fit_bundle(prof, rows["train"], rows["cal"], seed=seed, cfg={}, log=lambda *a, **k: None, k_train=3, k_cal=5,
                        note="REAL DATA (SKAB). Metrics in readiness.json are on held-out recordings.")
    bundle.manifest["data_minutes"] = round((len(rows["train"]) + len(rows["cal"])) / 60, 1)
    bundle.manifest["split"] = SKAB_SPLIT
    log("      calibrating alarm limits by running the engine over the calibration recordings ...")
    bundle.manifest["health_calibration"] = {
        "method": "engine run over calibration recordings, no faults; h = 1.5 x max CUSUM (test never used)",
        "sensors": calibrate_health_on_engine(prof, bundle, "skab", SKAB_SPLIT["cal"], log=log)}
    bundle.save(out_dir)

    log("[4/7] Inferability on held-out recordings ...")
    inf = inferability(bundle, prof, rows["test"])
    for r in inf:
        log(f"      {r['quantity']:14s} R²={r['r2']:6.3f} nMAE={r['nmae']:.3f} cover90={r['coverage_90']:.2f} -> {r['verdict']}")
    log("[5/7] Learning curves (how much history is needed) ...")
    lc = learning_curve(prof, rows["train"], rows["test"], [5, 10, 20, 40, 80, 160, 320], seed=seed)
    log(f"      minutes to within 10% of full-data error: {lc['minutes_to_within_10pct']}")
    log("[6/7] Condition model on held-out recordings ...")
    cond = condition_accuracy(bundle, prof, rows["test"])
    log(f"      accuracy {cond['accuracy_all']} (majority baseline {cond['majority_baseline']})")
    log("[7/7] Full engine over held-out recordings: false alarms (no faults), then injected-fault detection ...")
    fa = false_alarms(prof, bundle, "skab", SKAB_SPLIT["test"])
    fa_nopause = false_alarms(dataclasses.replace(prof, engine={}), bundle, "skab", SKAB_SPLIT["test"])
    for tag, r in (("with anomaly-aware pause", fa), ("without pause         ", fa_nopause)):
        log(f"      {tag}: {r['per_hour']:6.2f} false alarms/h over {r['hours']} h  by reason {r['by_reason']}  "
            f"(recording gaps: {r['recording_gaps']['episodes']} episodes)")
    kinds = [("dropout", 1.0), ("stuck", 1.0), ("drift", 2.0), ("noise", 2.0)]
    det = detection(prof, bundle, "skab", SKAB_SPLIT["test"], kinds)
    det_nopause = detection(dataclasses.replace(prof, engine={}), bundle, "skab", SKAB_SPLIT["test"], kinds)
    log(f"      detection with pause:    {det['summary']}")
    log(f"      detection without pause: {det_nopause['summary']}")
    fa = {**fa, "without_pause": fa_nopause}
    det = {**det, "without_pause": det_nopause["summary"]}

    report = {"schema": "understudy.readiness/1", "device": "skab-pump", "profile": prof.name,
              "bundle_sha256": bundle.manifest["sha256"], "dataset": "SKAB (GPL-3.0), held-out recordings",
              "split": SKAB_SPLIT, "inferability": inf, "learning_curve": lc, "condition": cond,
              "false_alarms": fa, "detection": det, "seconds": round(time.time() - t0, 1),
              "notes": ["All metrics are on recordings never used for training or calibration.",
                        "Coverage is the share of held-out values inside the 90% interval with all other sensors present.",
                        "Learning curves use the median model only, without masking, to isolate data volume.",
                        "False alarms: FAILED verdicts on held-out data with no injected faults. Moments when every "
                        "sensor went silent together are recording gaps and are counted separately.",
                        "Detection: faults injected at random moments of held-out recordings; time until the sensor "
                        "leaves HEALTHY, within 120 s. Fault sizes are relative to each sensor's spread in training "
                        "data (noise: 1.5 x severity x spread; drift: 2% of spread per second x severity).",
                        "Alarm limits were set by running the engine over the calibration recordings (not the test "
                        "recordings) with no faults."]}
    prev_file = Path(out_dir) / "readiness.json"
    hist = list(SEED_HISTORY)
    if prev_file.exists():
        hist = json.loads(prev_file.read_text(encoding="utf-8")).get("history") or hist
    entry = {"run": len(hist) + 1, "date": time.strftime("%Y-%m-%d"), "false_alarms_per_hour": fa["per_hour"],
             "false_alarms_per_hour_no_pause": fa["without_pause"]["per_hour"],
             "detected": {k: f"{v['detected']}/{v['trials']}" for k, v in det["summary"].items()},
             "change": change_note or "Re-run."}
    report["history"] = [*hist, entry]
    write_text(prev_file, json.dumps(report, indent=2))
    log(f"Done in {time.time() - t0:.0f} s -> {out_dir}")
    return report


if __name__ == "__main__":
    from understudy.onboard import (
        onboard_skab as _go,  # pickled classes must reference the package, not __main__
    )
    if len(sys.argv) > 1 and sys.argv[1] != "skab":
        raise SystemExit('Usage: python -m understudy.onboard skab ["what changed since the last run"]')
    _go(change_note=sys.argv[2] if len(sys.argv) > 2 else "")
