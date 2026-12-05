"""The estimator chain: physics -> learned model -> history -> prior.

The first step that qualifies wins, and its interval comes from conformal scores
collected for that exact step and stratum. Every result carries a trace (which
step, which sensors, which stratum, what the other steps would have said), which
the glass-box view displays.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np

from .conformal import ACI, ScoreTable, age_bucket, miss_bucket

NAN = float("nan")
Features = dict[str, float]

# ---- physics rules ------------------------------------------------------------------------
PhysicsFn = Callable[[Features, dict[str, Any]], float | None]
PHYSICS: dict[str, PhysicsFn] = {}
# The features each rule reads ("sensor_id.feature"). A profile that uses a rule must provide them; this is checked
# when the profile loads, so a renamed sensor fails at once instead of the rule silently returning nothing.
PHYSICS_REQUIRES: dict[str, tuple[str, ...]] = {}


def physics_rule(name: str, requires: tuple[str, ...]) -> Callable[[PhysicsFn], PhysicsFn]:
    def deco(fn: PhysicsFn) -> PhysicsFn:
        PHYSICS[name] = fn
        PHYSICS_REQUIRES[name] = requires
        return fn
    return deco


def _ok(x: float | None) -> bool:
    return x is not None and not math.isnan(x)


@physics_rule("rpm_from_vibration_1x", requires=('acc_de.f1x',))
def _rpm_vib(f: Features, cfg: dict[str, Any]) -> float | None:
    """Shaft speed is exactly the 1X vibration frequency times 60."""
    v = f.get("acc_de.f1x", NAN)
    return 60.0 * v if _ok(v) else None


@physics_rule("rpm_from_vibration_1x_pump", requires=('acc_pump.f1x',))
def _rpm_vib_pump(f: Features, cfg: dict[str, Any]) -> float | None:
    v = f.get("acc_pump.f1x", NAN)
    return 60.0 * v if _ok(v) else None


@physics_rule("rpm_from_current_sideband", requires=('current.f_side',))
def _rpm_current(f: Features, cfg: dict[str, Any]) -> float | None:
    """Eccentricity sidebands sit at f_line +/- f_r, so f_r = f_line - f_lower_sideband."""
    v = f.get("current.f_side", NAN)
    return 60.0 * (cfg.get("line_hz", 50.0) - v) if _ok(v) else None


@physics_rule("rpm_stopped", requires=('current.rms',))
def _rpm_stopped(f: Features, cfg: dict[str, Any]) -> float | None:
    """No motor current means the shaft is not driven."""
    i = f.get("current.rms", NAN)
    return 0.0 if _ok(i) and i < 1.0 else None


@physics_rule("yaw_rate_from_optical_flow", requires=('cam.flow_yaw',))
def _yaw_from_flow(f: Features, cfg: dict[str, Any]) -> float | None:
    """A head-fixed camera sees the scene sweep by exactly the head's turn rate (rigid body)."""
    v = f.get("cam.flow_yaw", NAN)
    return v if _ok(v) else None


@physics_rule("optical_flow_from_gyro", requires=('imu.yaw_rate',))
def _flow_from_gyro(f: Features, cfg: dict[str, Any]) -> float | None:
    """The reverse: the gyro's yaw rate predicts how fast the image should sweep."""
    v = f.get("imu.yaw_rate", NAN)
    return v if _ok(v) else None


# ---- quantity model ------------------------------------------------------------------------
@dataclass
class QuantityModel:
    qid: str
    owner: str
    unit: str
    input_cols: list[str]                     # feature columns from sensors other than the owner
    sensor_of_col: dict[str, str]
    physics: list[tuple[str, list[str]]]      # (rule name, sensors it needs)
    boosters: dict[float, lgb.Booster]
    prior: tuple[float, float]                # mean, std of the quantity in training data
    cal: ScoreTable = field(default_factory=ScoreTable)
    span: float = 1.0                         # typical range, used to floor tiny scales
    # Physics residuals grow with the value (e.g. optical flow vs gyro at fast head turns), so their conformal scores
    # are normalised: score = |y - v| / (1 + |v| / v0), half-width = q (1 + |v| / v0)  (Lei et al. 2018). Per rule.
    # Bundles trained before this have none and keep constant-width physics intervals.
    physics_v0: dict[str, float] = field(default_factory=dict)

    def x_row(self, feats: Features, usable: set[str], hist_value: float, hist_age: float) -> np.ndarray:
        row = [feats.get(c, NAN) if self.sensor_of_col[c] in usable else NAN for c in self.input_cols]
        row += [hist_value, hist_age]
        return np.asarray([row], dtype=np.float64)

    def ml_quantiles(self, x: np.ndarray) -> tuple[float, float, float]:
        lo = float(self.boosters[0.05].predict(x)[0])
        md = float(self.boosters[0.5].predict(x)[0])
        hi = float(self.boosters[0.95].predict(x)[0])
        lo, md, hi = sorted((lo, md, hi))
        return lo, md, hi

    def estimate(self, feats: Features, usable: set[str], hist: tuple[float, float] | None, aci: ACI | None,
                 cfg: dict[str, Any], alpha: float = 0.1) -> dict[str, Any]:
        """Run the chain with the owner treated as unavailable. Returns value, interval and a trace."""
        others = usable - {self.owner}
        trace: dict[str, Any] = {"candidates": []}
        hv, ha = (hist if hist is not None else (NAN, 999.0))
        ab = age_bucket(ha if hist is not None else None)

        def a_for(key: str) -> float:
            return aci.get(f"{self.qid}|{key}") if aci is not None else alpha

        result: dict[str, Any] | None = None
        # 1) physics
        for rule, needs in self.physics:
            if not set(needs) <= others:
                continue
            v = PHYSICS[rule](feats, cfg)
            if v is None:
                continue
            key = f"physics|{rule}"
            q, used_stratum, n = self.cal.quantile(key, a_for(key))
            if math.isinf(q):
                q = 0.02 * max(abs(v), self.span * 0.01)
            else:
                v0 = getattr(self, "physics_v0", {}).get(rule)
                if v0:
                    q *= 1.0 + abs(v) / v0
            cand = {"method": "physics", "rule": rule, "value": v, "lo": v - q, "hi": v + q, "stratum": used_stratum,
                    "n_cal": n, "sensors": list(needs), "aci_key": key}
            trace["candidates"].append(cand)
            if result is None:
                result = cand
        # 2) learned model (needs at least one other sensor or history)
        n_missing = len([s for s in set(self.sensor_of_col.values()) if s not in others])
        if others & set(self.sensor_of_col.values()) or hist is not None:
            x = self.x_row(feats, others, hv, ha)
            lo, md, hi = self.ml_quantiles(x)
            key = f"ml|{miss_bucket(n_missing)}|{ab}"
            q, used_stratum, n = self.cal.quantile(key, a_for(key),
                                                   (f"ml|{miss_bucket(n_missing)}|none", "ml|miss2+|none"))
            if math.isinf(q):
                q = 0.5 * (hi - lo)
            sensors = sorted(others & set(self.sensor_of_col.values()))
            cand = {"method": "model", "rule": "lightgbm-quantile", "value": md, "lo": lo - q, "hi": hi + q,
                    "stratum": used_stratum, "n_cal": n, "sensors": sensors + (["history"] if hist is not None else []),
                    "aci_key": key}
            trace["candidates"].append(cand)
            if result is None and (sensors or hist is not None):
                result = cand
        # 3) history
        if hist is not None and ha < 60:
            key = f"history|{ab}"
            q, used_stratum, n = self.cal.quantile(key, a_for(key))
            if math.isinf(q):
                q = self.prior[1] * 1.645
            cand = {"method": "history", "rule": "last-value", "value": hv, "lo": hv - q, "hi": hv + q,
                    "stratum": used_stratum, "n_cal": n, "sensors": ["history"], "aci_key": key}
            trace["candidates"].append(cand)
            if result is None:
                result = cand
        # 4) prior
        mu, sd = self.prior
        cand = {"method": "prior", "rule": "training-distribution", "value": mu, "lo": mu - 1.645 * sd,
                "hi": mu + 1.645 * sd, "stratum": "prior", "n_cal": 0, "sensors": ["prior"], "aci_key": "prior"}
        trace["candidates"].append(cand)
        if result is None:
            result = cand
        out = dict(result)
        out["trace"] = trace
        out["alpha"] = a_for(result["aci_key"])
        return out

    def scale(self, est: dict[str, Any]) -> float:
        """Approximate standard deviation implied by a 90% interval (half-width / 1.645)."""
        hw = 0.5 * (est["hi"] - est["lo"])
        return max(hw / 1.645, 1e-3 * self.span, 1e-9)
