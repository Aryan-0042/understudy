"""Benchmark the engine on the two twins against the hypotheses in docs/benchmark.md (written before this ran).

Every scenario runs two engines on the same twin data: one gets an injected fault, the other the clean signal. The clean
engine's reading is the truth for "what the sensor would have said", and the clean engine doubles as a fault-free run
for counting false alarms.

    uv run python -W ignore scripts/benchmark.py [--seeds 3] [--workers 8]   ->  artifacts/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEVICES = ["pump-motor-twin", "ar-glasses-twin"]
CLEAN_S, FAULT_S, AFTER_S = 30.0, 60.0, 30.0
SEED0 = 5000                      # twins' training used seeds 7.. and 107..; these are different sessions
HARD = {"dropout", "stuck"}
IMAGE = {"camera", "thermal_image"}

_cache: dict[str, tuple] = {}


def assets(device: str) -> tuple:
    if device not in _cache:
        from understudy.profiles import load_profile
        from understudy.train import Bundle
        _cache[device] = (load_profile(ROOT / "profiles" / f"{device}.yaml"), Bundle.load(ROOT / "artifacts" / device))
    return _cache[device]


def is_hard(kind: str, modality: str) -> bool:
    return kind in HARD or (kind == "occlusion" and modality in IMAGE)


def run(job: tuple[str, str, str, int]) -> dict:
    from understudy.engine import Engine
    from understudy.faults import FaultInjector
    from understudy.sim import make_twin, training_script
    device, sensor, kind, seed = job
    prof, bundle = assets(device)
    twin = make_twin(prof, training_script(prof, np.random.default_rng(seed)), seed=seed, loop=True)
    clean = Engine(prof, bundle, run_id=f"clean-{seed}")
    faulty = Engine(prof, bundle, run_id=f"fault-{seed}")
    inj = FaultInjector(seed=seed)
    dt = 1.0 / prof.tick_hz
    for _ in range(int(2.5 / dt)):                      # fill windows, like a session's warm-up
        for p in twin.step(dt):
            clean.push(p)
            faulty.push(p)
    owned = [q for q in prof.quantities if q.owner == sensor]
    t_inj = twin.t + CLEAN_S
    t_end_fault = t_inj + FAULT_S
    t_stop = t_end_fault + AFTER_S
    injected = False
    detect_t = None
    other_flagged: set[str] = set()
    cover, err_shown, err_naive, err_hold = [], [], [], []
    hold: dict[str, float] = {}
    violations_obs_failed = 0
    clean_alarms = 0
    prev_clean = {s.id: "HEALTHY" for s in prof.sensors}
    while twin.t < t_stop:
        if not injected and twin.t >= t_inj:
            inj.add(sensor, kind, twin.t, FAULT_S, 1.0)
            injected = True
        for p in twin.step(dt):
            clean.push(p)
            fp = inj.apply(p)
            if fp is not None:
                faulty.push(fp)
        t = twin.t
        tc, tf = clean.tick(t), faulty.tick(t)
        hc = {h["sensor"]: h["state"] for h in tc["health"]}
        hf = {h["sensor"]: h["state"] for h in tf["health"]}
        # false alarms on the clean engine (after a 10 s settling period)
        if t > 12.5:
            clean_alarms += sum(1 for s in hc if hc[s] != "HEALTHY" and prev_clean[s] == "HEALTHY")
        prev_clean = hc
        ec = {e["quantity"]: e for e in tc["estimates"]}
        ef = {e["quantity"]: e for e in tf["estimates"]}
        for e in tf["estimates"]:
            if e["provenance"] == "OBSERVED" and hf.get(e["owner"]) == "FAILED":
                violations_obs_failed += 1
        if not injected:
            for q in owned:
                if ec[q.id]["provenance"] == "OBSERVED" and ec[q.id]["value"] is not None and math.isfinite(ec[q.id]["value"]):
                    hold[q.id] = ec[q.id]["value"]
            continue
        in_fault = t < t_end_fault
        if in_fault:
            if detect_t is None and hf[sensor] != "HEALTHY":
                detect_t = t - t_inj
            other_flagged |= {s for s, st in hf.items() if s != sensor and st == "FAILED"}
            for q in owned:
                truth = ec[q.id]
                if truth["provenance"] != "OBSERVED" or truth["value"] is None or not math.isfinite(truth["value"]):
                    continue
                y = truth["value"]
                shown = ef[q.id]
                if shown["provenance"] == "AI_INFERRED" and shown["interval"][0] is not None:
                    cover.append(bool(shown["interval"][0] <= y <= shown["interval"][1]))
                naive = faulty.last_feats.get(f"{q.owner}.{q.feature}", math.nan)
                if shown["value"] is not None and math.isfinite(shown["value"]) and math.isfinite(naive):
                    scale = bundle.quantities[q.id].span or 1.0          # errors in units of the quantity's normal range
                    err_shown.append(abs(shown["value"] - y) / scale)
                    err_naive.append(abs(naive - y) / scale)
                    if q.id in hold:
                        err_hold.append(abs(hold[q.id] - y) / scale)
    modality = prof.sensor(sensor).modality
    return {"device": device, "sensor": sensor, "modality": modality, "kind": kind, "seed": seed,
            "hard": is_hard(kind, modality), "detect_s": detect_t, "other_sensors_failed": sorted(other_flagged),
            "coverage": cover, "err_shown": err_shown, "err_naive": err_naive, "err_hold": err_hold,
            "provenance_violations": int(tf["provenance_violations"]) + int(tc["provenance_violations"]),
            "observed_from_failed": violations_obs_failed,
            "clean_alarms": clean_alarms, "clean_hours": (t_stop - 12.5) / 3600.0}


# ---- statistics ---------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def poisson_ci(k: int, exposure: float) -> tuple[float, float]:
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return (round(lo / exposure, 3), round(hi / exposure, 3))


def boot(rows: list[dict], stat, n: int = 2000, seed: int = 1) -> tuple[float, float]:
    """Cluster bootstrap over scenarios (ticks within a scenario are correlated)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(rows), len(rows))
        v = stat([rows[i] for i in idx])
        if math.isfinite(v):
            vals.append(v)
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)) if vals else (math.nan, math.nan)


def pooled(rows: list[dict], key: str) -> list:
    return [x for r in rows for x in r[key]]


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    # H1 coverage
    cov = pooled(rows, "coverage")
    cr = [r for r in rows if r["coverage"]]
    cstat = lambda rs: float(np.mean(pooled(rs, "coverage"))) if pooled(rs, "coverage") else math.nan  # noqa: E731
    out["H1"] = {"coverage": round(float(np.mean(cov)), 4) if cov else None, "ticks": len(cov), "scenarios": len(cr),
                 "ci95_bootstrap": boot(cr, cstat), "ci95_wilson_ticks": wilson(sum(cov), len(cov)),
                 "pass": bool(cov) and float(np.mean(cov)) >= 0.85}
    # H2 error of what is shown vs the faulty sensor's own reading
    er = [r for r in rows if r["err_shown"]]
    med = lambda rs, k: float(np.median(pooled(rs, k))) if pooled(rs, k) else math.nan  # noqa: E731
    diff = lambda rs: med(rs, "err_naive") - med(rs, "err_shown")  # noqa: E731
    ci = boot(er, diff)
    out["H2"] = {"median_err_shown": round(med(er, "err_shown"), 4), "median_err_sensor": round(med(er, "err_naive"), 4),
                 "median_err_hold_last": round(med([r for r in er if r["err_hold"]], "err_hold"), 4),
                 "units": "fraction of the quantity's normal range (5-95 percentile span in training)",
                 "difference_sensor_minus_shown": round(diff(er), 4), "ci95_bootstrap": ci, "scenarios": len(er),
                 "pass": bool(er) and ci[0] > 0}
    # H3 detection
    for tag, hard, limit, target in (("H3a", True, 5.0, 0.95), ("H3b", False, 60.0, 0.70)):
        rs = [r for r in rows if r["hard"] == hard]
        k = sum(1 for r in rs if r["detect_s"] is not None and r["detect_s"] <= limit)
        delays = sorted(r["detect_s"] for r in rs if r["detect_s"] is not None)
        out[tag] = {"detected": k, "scenarios": len(rs), "rate": round(k / len(rs), 4) if rs else None,
                    "ci95_wilson": wilson(k, len(rs)), "median_delay_s": delays[len(delays) // 2] if delays else None,
                    "limit_s": limit, "pass": bool(rs) and k / len(rs) >= target}
    # H4 false alarms
    k, hrs = sum(r["clean_alarms"] for r in rows), sum(r["clean_hours"] for r in rows)
    out["H4"] = {"alarms": k, "hours": round(hrs, 2), "per_hour": round(k / hrs, 3), "ci95_poisson": poisson_ci(k, hrs),
                 "pass": k / hrs <= 1.0}
    # H5 provenance
    pv, of = sum(r["provenance_violations"] for r in rows), sum(r["observed_from_failed"] for r in rows)
    out["H5"] = {"provenance_violations": pv, "observed_from_failed_sensor": of, "pass": pv == 0 and of == 0}
    # collateral: healthy sensors marked FAILED while another sensor had the fault
    coll = [r for r in rows if r["other_sensors_failed"]]
    out["collateral"] = {"scenarios_with_another_sensor_failed": len(coll), "of": len(rows),
                         "examples": [f"{r['device']}:{r['sensor']}:{r['kind']}->{r['other_sensors_failed']}" for r in coll[:12]]}
    return out


def per_kind(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["device"], r["sensor"], r["kind"]) for r in rows})
    for d, s, k in keys:
        rs = [r for r in rows if (r["device"], r["sensor"], r["kind"]) == (d, s, k)]
        det = [r["detect_s"] for r in rs]
        cov = pooled(rs, "coverage")
        es, en = pooled(rs, "err_shown"), pooled(rs, "err_naive")
        out.append({"device": d, "sensor": s, "fault": k, "hard": rs[0]["hard"], "runs": len(rs),
                    "detected": sum(x is not None for x in det),
                    "delay_s": [None if x is None else round(x, 2) for x in det],
                    "coverage": round(float(np.mean(cov)), 3) if cov else None,
                    "median_err_shown": round(float(np.median(es)), 4) if es else None,
                    "median_err_sensor": round(float(np.median(en)), 4) if en else None,
                    "other_failed": sorted({x for r in rs for x in r["other_sensors_failed"]})})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None, help="device id, for a quick check")
    ap.add_argument("--first-seed", type=int, default=SEED0)
    ap.add_argument("--out", default=None, help="output file name in artifacts/")
    a = ap.parse_args()
    from understudy.profiles import load_profile
    jobs = []
    for d in DEVICES:
        if a.only and d != a.only:
            continue
        prof = load_profile(ROOT / "profiles" / f"{d}.yaml")
        for s, kinds in prof.faults.items():
            for k in kinds:
                for i in range(a.seeds):
                    jobs.append((d, s, k, a.first_seed + i))
    t0 = time.time()
    print(f"{len(jobs)} scenarios on {a.workers} workers ...", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs), 1):
            rows.append(r)
            if i % 8 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["device"], r["sensor"], r["kind"], r["seed"]))
    res = {"schema": "understudy.benchmark/1", "date": time.strftime("%Y-%m-%d"), "seconds": round(time.time() - t0),
           "setup": {"devices": DEVICES, "seeds": a.seeds, "clean_s": CLEAN_S, "fault_s": FAULT_S, "after_s": AFTER_S,
                     "severity": 1.0, "first_seed": a.first_seed},
           "all": summarise(rows), "by_device": {d: summarise([r for r in rows if r["device"] == d])
                                                 for d in DEVICES if any(r["device"] == d for r in rows)},
           "by_fault": per_kind(rows)}
    out = ROOT / "artifacts" / (a.out or ("benchmark.json" if not a.only else f"benchmark-{a.only}.json"))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["all"], indent=1))


if __name__ == "__main__":
    main()
