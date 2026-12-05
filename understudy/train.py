"""Profile-driven training: data -> features -> models -> calibration -> hashed bundle.

Usage:  uv run python -m understudy.train profiles/pump-motor-twin.yaml artifacts/pump-motor-twin

Key ideas (all re-implemented here, see docs/disclosure.md):
- Self-supervised targets: while every sensor is healthy, each sensor's own reading
  is the ground truth for predicting it from the others. No manual labels needed
  for the quantities.
- Missing-data augmentation (Zaffran et al. 2023; ModDrop): every training row is
  copied with random sensors masked and a random "outage age", so one model serves
  every failure pattern and learns how fast the last known value goes stale.
- Calibration on *separate* runs, per stratum (failure pattern x outage age), so
  the 90% intervals hold per pattern rather than only on average.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from .buffers import SensorBuffer
from .features import extract
from .health import HealthParams
from .infer.conformal import ScoreTable, age_bucket, conformal_quantile, miss_bucket
from .infer.estimators import PHYSICS, QuantityModel
from .infer.state import StateModel
from .profiles import Profile, load_profile
from .sim import training_script as twin_training_script
from .sim.machine import STATES, Segment

AGES = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0])
LGB_PARAMS = dict(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                  subsample=0.9, subsample_freq=1, colsample_bytree=0.9, verbose=-1)


@dataclass
class Bundle:
    profile_name: str
    feature_cols: list[str]
    sensor_of_col: dict[str, str]
    quantities: dict[str, QuantityModel]
    state: StateModel
    health: dict[str, HealthParams]
    config: dict[str, Any]
    manifest: dict[str, Any] = field(default_factory=dict)
    # Per feature column, the range seen in training (0.5-99.5 percentile, padded by a quarter of that span).
    # Used by the engine's optional out-of-distribution guard. Bundles trained before this field have none.
    envelope: dict[str, tuple[float, float]] = field(default_factory=dict)

    def save(self, folder: str | Path) -> str:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        blob = pickle.dumps(self)
        digest = hashlib.sha256(blob).hexdigest()
        from .atomic import write_bytes, write_text
        write_bytes(folder / "bundle.pkl", blob)      # each file is replaced whole; a crash in between leaves a hash
        self.manifest["sha256"] = digest              # mismatch that Bundle.load reports, never a silent half-file
        write_text(folder / "manifest.json", json.dumps(self.manifest, indent=2))
        return digest

    @staticmethod
    def load(folder: str | Path) -> Bundle:
        """Load a bundle this project trained. The file's hash must match manifest.json (integrity check).
        Pickle runs code on load, so only load bundles you produced yourself."""
        folder = Path(folder)
        blob = (folder / "bundle.pkl").read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        mf = folder / "manifest.json"
        if mf.exists():
            want = json.loads(mf.read_text(encoding="utf-8")).get("sha256")
            if want and want != digest:
                raise ValueError(f"{folder}/bundle.pkl does not match manifest.json (sha256 {digest[:12]}… ≠ {want[:12]}…)")
        b: Bundle = pickle.loads(blob)
        b.manifest["sha256"] = digest
        return b


# ---- data collection -------------------------------------------------------------------------
def training_script(rng: np.random.Generator) -> list[Segment]:
    segs: list[Segment] = []
    for st in STATES:
        loads = [0.0] if st == "OFF" else list(rng.choice([0.35, 0.5, 0.65, 0.8, 0.95], 3, replace=False))
        for ld in loads:
            segs.append(Segment(float(rng.uniform(40, 75)), st, float(ld), float(rng.uniform(0.7, 1.3))))
    rng.shuffle(segs)
    return segs


def collect(profile: Profile, script: list[Segment], seed: int, hop_s: float = 1.0,
            warmup_s: float = 2.5, session: int = 0) -> list[dict[str, Any]]:
    from .sim import make_twin
    twin = make_twin(profile, script, seed=seed, loop=False)
    bufs = {s.id: SensorBuffer(s) for s in profile.sensors}
    dt = 1.0 / profile.tick_hz
    total = sum(s.duration_s for s in script)
    hop = max(1, int(round(hop_s / dt)))
    rows: list[dict[str, Any]] = []
    for i in range(int(total / dt)):
        for p in twin.step(dt):
            bufs[p.sensor].push(p)
        if i % hop or twin.t < warmup_s:
            continue
        row: dict[str, Any] = {}
        for s in profile.sensors:
            v, _ = extract(s.modality, bufs[s.id].window(twin.t), s.config)
            for k, val in v.items():
                row[f"{s.id}.{k}"] = val if math.isfinite(val) else math.nan
        tr = twin.truth()
        row["_t"], row["_state"], row["_session"] = twin.t, tr.state, session
        rows.append(row)
    return rows


def feature_columns(profile: Profile, rows: list[dict[str, Any]]) -> tuple[list[str], dict[str, str]]:
    cols = sorted(k for k in rows[0] if not k.startswith("_"))
    return cols, {c: c.split(".")[0] for c in cols}


def truth_of(profile: Profile, qid: str, row: dict[str, Any]) -> float:
    q = profile.quantity(qid)
    return float(row.get(f"{q.owner}.{q.feature}", math.nan))


# ---- history lookups (never across a session boundary) ---------------------------------------------
def session_index(rows: list[dict[str, Any]]) -> list[np.ndarray]:
    """Row indices of each session, in time order. Rows without `_session` form one session."""
    groups: dict[Any, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get("_session", 0), []).append(i)
    out = []
    for idx in groups.values():
        a = np.asarray(idx)
        out.append(a[np.argsort([rows[i]["_t"] for i in idx], kind="stable")])
    return out


def lagged(t: np.ndarray, y: np.ndarray, sessions: list[np.ndarray], lag: float) -> np.ndarray:
    """y at (t - lag) within each row's own session (linear interpolation); NaN where that is before the session."""
    out = np.full(len(t), np.nan)
    for idx in sessions:
        ts, ys = t[idx], y[idx]
        ok = np.isfinite(ys)
        if ok.sum() < 2:
            continue
        want = ts - lag
        v = np.interp(want, ts[ok], ys[ok])
        v[want < ts[0]] = np.nan
        out[idx] = v
    return out


# ---- augmentation --------------------------------------------------------------------------------
def augment(rows: list[dict[str, Any]], qm_cols: list[str], sensor_of_col: dict[str, str], owner: str,
            y: np.ndarray, t: np.ndarray, rng: np.random.Generator, k: int, p_mask: float = 0.35
            ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    others = sorted({sensor_of_col[c] for c in qm_cols})
    X, Y, strata = [], [], []
    base = np.asarray([[r.get(c, math.nan) for c in qm_cols] for r in rows], dtype=np.float64)
    # per-session (times, values) with finite values only, for history lookups inside the row's own session
    sess_of = np.empty(len(rows), dtype=np.int64)
    series: list[tuple[np.ndarray, np.ndarray]] = []
    for g, idx in enumerate(session_index(rows)):
        sess_of[idx] = g
        ok = np.isfinite(y[idx])
        series.append((t[idx][ok], y[idx][ok]))
    for _ in range(k):
        for i in range(len(rows)):
            if not math.isfinite(y[i]):
                continue
            missing = {s for s in others if rng.random() < p_mask}
            x = base[i].copy()
            for j, c in enumerate(qm_cols):
                if sensor_of_col[c] in missing:
                    x[j] = math.nan
            if rng.random() < 0.25:
                hv, ha = math.nan, 999.0
            else:
                ha = float(rng.choice(AGES) * rng.uniform(0.8, 1.2))
                ts, ys = series[sess_of[i]]
                want = t[i] - ha
                hv = float(np.interp(want, ts, ys)) if len(ts) >= 2 and want >= ts[0] else math.nan
                if not math.isfinite(hv):
                    ha = 999.0
            X.append(np.concatenate([x, [hv, ha]]))
            Y.append(y[i])
            strata.append(f"{miss_bucket(len(missing))}|{age_bucket(ha if ha < 999 else None)}")
    return np.asarray(X), np.asarray(Y), strata


# ---- main training ---------------------------------------------------------------------------------
def train(profile_path: str, out_dir: str, n_train_sessions: int = 3, seed: int = 7, verbose: bool = True) -> Bundle:
    """Train from the digital twin: simulate sessions, then fit the bundle."""
    t_start = time.time()
    prof = load_profile(profile_path)
    log = print if verbose else (lambda *a, **k: None)
    log(f"[1/6] Simulating {n_train_sessions} training sessions + 1 calibration session from the twin ...")
    train_rows: list[dict[str, Any]] = []
    for s in range(n_train_sessions):
        train_rows += collect(prof, twin_training_script(prof, np.random.default_rng(seed + s)), seed=seed + s, session=s)
    cal_rows = collect(prof, twin_training_script(prof, np.random.default_rng(seed + 100)), seed=seed + 100, session=100)
    log(f"      {len(train_rows)} training windows, {len(cal_rows)} calibration windows "
        f"({(len(train_rows) + len(cal_rows)) / 60:.0f} simulated minutes)")
    bundle = fit_bundle(prof, train_rows, cal_rows, seed=seed, cfg={"line_hz": 50.0}, log=log, t_start=t_start,
                        note="Twin data is SIMULATED (datasheet-grounded). Metrics here are held-out simulation metrics.")
    digest = bundle.save(out_dir)
    log(f"[6/6] Saved bundle to {out_dir} (sha256 {digest[:12]}…) in {time.time() - t_start:.0f} s")
    return bundle


def fit_bundle(prof: Profile, train_rows: list[dict[str, Any]], cal_rows: list[dict[str, Any]], seed: int = 7,
               cfg: dict[str, Any] | None = None, log: Any = print, t_start: float | None = None, note: str = "",
               state_key: str = "_state", k_train: int = 5, k_cal: int = 8) -> Bundle:
    """Fit quantity models, conformal tables, the state model and health thresholds from feature rows.

    Rows are what the runtime feature path produces (sensor buffers -> plugins), plus `_t` (seconds, increasing
    within a session) and `_state` (label). Training and calibration rows must come from different sessions."""
    t_start = t_start or time.time()
    rng = np.random.default_rng(seed)
    cols, sensor_of_col = feature_columns(prof, train_rows)
    sim_cfg = dict(cfg or {})

    t_tr = np.asarray([r["_t"] for r in train_rows])
    t_ca = np.asarray([r["_t"] for r in cal_rows])
    cal_sessions = session_index(cal_rows)
    quantities: dict[str, QuantityModel] = {}
    metrics: dict[str, Any] = {}
    log("[2/6] Training cross-sensor quantile models (LightGBM, masked augmentation) ...")
    for q in prof.quantities:
        in_cols = [c for c in cols if sensor_of_col[c] != q.owner]
        y_tr = np.asarray([truth_of(prof, q.id, r) for r in train_rows])
        y_ca = np.asarray([truth_of(prof, q.id, r) for r in cal_rows])
        # OFF state: a stopped shaft reads 0 rpm even though no pulses arrive
        X, Y, _ = augment(train_rows, in_cols, sensor_of_col, q.owner, y_tr, t_tr, rng, k=k_train)
        boosters = {}
        for a in (0.05, 0.5, 0.95):
            m = lgb.LGBMRegressor(objective="quantile", alpha=a, random_state=seed, **LGB_PARAMS)
            m.fit(X, Y)
            boosters[a] = m.booster_
        fin = y_tr[np.isfinite(y_tr)]
        prior = (float(np.mean(fin)), float(np.std(fin) + 1e-9))
        span = float(np.percentile(fin, 95) - np.percentile(fin, 5) + 1e-9)
        physics = [(r.rule, r.needs) for r in prof.physics if r.quantity == q.id]
        qm = QuantityModel(q.id, q.owner, q.unit, in_cols, sensor_of_col, physics, boosters, prior, ScoreTable(), span)

        # ---- calibration on held-out session ----
        Xc, Yc, strata = augment(cal_rows, in_cols, sensor_of_col, q.owner, y_ca, t_ca, rng, k=k_cal)
        lo = boosters[0.05].predict(Xc)
        md = boosters[0.5].predict(Xc)
        hi = boosters[0.95].predict(Xc)
        lo, md, hi = np.minimum.reduce([lo, md, hi]), np.median(np.vstack([lo, md, hi]), axis=0), np.maximum.reduce([lo, md, hi])
        cqr = np.maximum(lo - Yc, Yc - hi)
        by: dict[str, list[float]] = {}
        for s_, sc in zip(strata, cqr, strict=True):
            by.setdefault(f"ml|{s_}", []).append(float(sc))
            by.setdefault(f"ml|{s_.split('|')[0]}|none", []).append(float(sc)) if not s_.endswith("none") else None
        for key, vals in by.items():
            qm.cal.add(key, vals)
        # history scores
        for ab_, ages in (("0-2s", (0.5, 1.0, 1.5)), ("2-10s", (2.0, 4.0, 8.0)), ("10-60s", (15.0, 30.0, 60.0))):
            sc = []
            for a in ages:
                hv = lagged(t_ca, y_ca, cal_sessions, a)
                ok = np.isfinite(hv) & np.isfinite(y_ca)
                sc += list(np.abs(y_ca[ok] - hv[ok]))
            qm.cal.add(f"history|{ab_}", sc)
        # physics scores
        for rule, _needs in physics:
            pairs = []
            for r, yv in zip(cal_rows, y_ca, strict=True):
                v = PHYSICS[rule](r, sim_cfg)
                if v is not None and math.isfinite(yv) and math.isfinite(v):
                    pairs.append((yv, v))
            if pairs:
                # normalised scores (see QuantityModel.physics_v0); v0 floored so values near zero keep an absolute part
                v0 = max(float(np.median([abs(v) for _, v in pairs])), 0.1 * span, 1e-9)
                qm.physics_v0[rule] = v0
                qm.cal.add(f"physics|{rule}", [abs(yv - v) / (1.0 + abs(v) / v0) for yv, v in pairs])
        # held-out quality of the learned model with ALL other sensors present
        full = [i for i, s_ in enumerate(strata) if s_.startswith("miss0|none")]
        if full:
            nmae = float(np.mean(np.abs(md[full] - Yc[full])) / (np.std(Yc[full]) + 1e-9))
            # (Coverage is NOT reported here: these rows calibrated the intervals, so it would be in-sample.
            #  Held-out coverage comes from the benchmark.)
        else:
            nmae = math.nan
        metrics[q.id] = {"nmae_all_others": round(nmae, 3), "n_train_rows": int(len(Y)),
                         "physics_rules": [p[0] for p in physics],
                         "strata": {k: qm.cal.n(k) for k in sorted(qm.cal.scores)}}
        quantities[q.id] = qm
        log(f"      {q.id:15s} nMAE(all other sensors)={nmae:.3f}  physics={[p[0] for p in physics] or '-'}")

    log("[3/6] Training the state classifier (masked augmentation) ...")
    classes = [s for s in prof.states]
    sens = sorted(set(sensor_of_col.values()))

    def masked(rows: list[dict[str, Any]], k: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
        X, Y, nm = [], [], []
        base = np.asarray([[r.get(c, math.nan) for c in cols] for r in rows])
        lab = np.asarray([classes.index(r[state_key]) for r in rows])
        for _ in range(k):
            for i in range(len(rows)):
                miss = {s for s in sens if rng.random() < 0.3}
                x = base[i].copy()
                for j, c in enumerate(cols):
                    if sensor_of_col[c] in miss:
                        x[j] = math.nan
                X.append(x)
                Y.append(lab[i])
                nm.append(len(miss))
        return np.asarray(X), np.asarray(Y), nm

    Xs, Ys, _ = masked(train_rows, 4)
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=len(classes), random_state=seed, **LGB_PARAMS)
    clf.fit(Xs, Ys)
    Xc, Yc, nm = masked(cal_rows, 6)
    P = clf.booster_.predict(Xc)
    scores = 1 - P[np.arange(len(Yc)), Yc]
    lac = {}
    for b in ("miss0", "miss1", "miss2+"):
        idx = [i for i, n in enumerate(nm) if miss_bucket(n) == b]
        lac[b] = conformal_quantile(scores[idx], 0.1) if idx else 0.9
    acc_full = float(np.mean(np.argmax(P[[i for i, n in enumerate(nm) if n == 0]], axis=1) ==
                             Yc[[i for i, n in enumerate(nm) if n == 0]]))
    prior_s = np.bincount(Ys, minlength=len(classes)) / len(Ys)
    state_model = StateModel(classes, cols, sensor_of_col, clf.booster_, prior_s, lac, tick_hz=prof.tick_hz)
    log(f"      accuracy with all sensors (held-out) = {acc_full:.3f};  LAC thresholds {lac}")

    log("[4/6] Calibrating CUSUM thresholds on clean held-out data (target: no false alarms) ...")
    health = {}
    usable_all = set(prof.sensor_ids)
    z_cap = 8.0
    for s in prof.sensors:
        owned = [q for q in prof.quantities if q.owner == s.id]
        per_q: dict[str, np.ndarray] = {}
        for q in owned:
            qm = quantities[q.id]
            zq = []
            for r in cal_rows:
                yv = truth_of(prof, q.id, r)
                if not math.isfinite(yv):
                    zq.append(0.0)
                    continue
                est = qm.estimate(r, usable_all, None, None, sim_cfg)
                zq.append(min(z_cap, abs(yv - est["value"]) / qm.scale(est)))
            per_q[q.id] = np.asarray(zq)
        # Keep only cross-checks whose clean residuals are well-behaved (inferable quantities)
        checks = [qid for qid, z in per_q.items() if np.percentile(z, 99) <= 5.0]
        for qid, z in per_q.items():
            log(f"      check {qid:15s} clean z p50={np.median(z):.2f} p99={np.percentile(z, 99):.2f} "
                f"{'kept' if qid in checks else 'dropped (not reliably inferable)'}")
        zs = np.max(np.vstack([per_q[c] for c in checks]), axis=0) if checks else np.zeros(len(cal_rows))
        # k = clean 95th percentile: on healthy data the sum only grows 5% of the time,
        # so a genuine fault (z well above normal) accumulates quickly.
        k = float(max(1.0, np.percentile(zs, 95)))
        # Runtime ticks at 4 Hz while rows are 1 s apart: repeat each z 4x for the CUSUM simulation
        S, smax = 0.0, 0.0
        for z in np.repeat(zs, int(prof.tick_hz)):
            S = max(0.0, S + z - k)
            smax = max(smax, S)
        h = float(max(6.0, 1.5 * smax))
        health[s.id] = HealthParams(cusum_k=k, cusum_h=h, z_recover=max(3.0, k * 1.5), checks=checks, z_cap=z_cap)
        log(f"      {s.id:9s} clean z p95={k:.2f}  max CUSUM={smax:.1f}  -> k={k:.2f}, h={h:.1f}")

    log("[5/6] Writing manifest ...")
    manifest = {
        "profile": prof.name, "created_unix": int(time.time()), "seed": seed,
        "train_windows": len(train_rows), "calibration_windows": len(cal_rows),
        "simulated_minutes": round((len(train_rows) + len(cal_rows)) / 60, 1),
        "quantities": metrics, "state_accuracy_all_sensors": round(acc_full, 3), "lac": lac,
        "health": {k: {"cusum_k": round(v.cusum_k, 2), "cusum_h": round(v.cusum_h, 2), "checks": v.checks}
                   for k, v in health.items()},
        "train_seconds": round(time.time() - t_start, 1),
        "note": note,
    }
    envelope = {}
    for c in cols:
        v = np.asarray([r.get(c, math.nan) for r in train_rows], dtype=float)
        v = v[np.isfinite(v)]
        if len(v) >= 10:
            lo, hi = float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5))
            pad = 0.25 * (hi - lo) + 1e-6 * max(1.0, abs(lo), abs(hi))
            envelope[c] = (lo - pad, hi + pad)
    return Bundle(prof.name, cols, sensor_of_col, quantities, state_model, health, sim_cfg, manifest, envelope)


if __name__ == "__main__":
    # Import through the package so pickled classes reference `understudy.train`, not `__main__`.
    from understudy.train import train as _train
    prof_path = sys.argv[1] if len(sys.argv) > 1 else "profiles/pump-motor-twin.yaml"
    out = sys.argv[2] if len(sys.argv) > 2 else "artifacts/pump-motor-twin"
    _train(prof_path, out)
