"""Machine/situation state: classifier + sticky HMM + conformal prediction set.

HMM forward step ("historical context"):
    belief_t(s) ∝ L_t(s)^rho * sum_s' A(s', s) belief_{t-1}(s')
with L_t(s) = p(s | x_t) / pi(s) (Bayes: p(x|s) ∝ p(s|x)/p(s)), A sticky
(stay with probability 1 - eps), and rho in [0, 1] the mean reliability of the
sensors that are still usable. With rho = 0 the belief simply follows A and drifts
toward uniform: confidence decays when there is no evidence.

Prediction set (LAC): include class c if belief(c) >= 1 - q, with q the conformal
quantile of 1 - p(true class) on calibration data, per number of missing sensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

from .conformal import miss_bucket


@dataclass
class StateModel:
    classes: list[str]
    cols: list[str]
    sensor_of_col: dict[str, str]
    booster: lgb.Booster
    prior: np.ndarray
    lac_q: dict[str, float]
    dwell_s: float = 30.0
    tick_hz: float = 4.0
    belief: np.ndarray | None = field(default=None)

    def probs(self, feats: dict[str, float], usable: set[str]) -> np.ndarray:
        x = np.asarray([[feats.get(c, np.nan) if self.sensor_of_col[c] in usable else np.nan for c in self.cols]])
        p = np.asarray(self.booster.predict(x))[0]
        return p / p.sum()

    def step(self, feats: dict[str, float], usable: set[str], rho: float) -> dict:
        k = len(self.classes)
        p = self.probs(feats, usable) if usable else self.prior.copy()
        eps = 1.0 / (self.dwell_s * self.tick_hz)
        A = np.full((k, k), eps / (k - 1))
        np.fill_diagonal(A, 1 - eps)
        prev = self.belief if self.belief is not None else self.prior
        pred = prev @ A
        lik = np.clip(p / np.maximum(self.prior, 1e-6), 1e-9, None) ** float(np.clip(rho, 0.0, 1.0))
        b = pred * lik
        b = b / b.sum()
        self.belief = b
        n_missing = len(set(self.sensor_of_col.values()) - usable)
        q = self.lac_q.get(miss_bucket(n_missing), self.lac_q.get("miss2+", 0.9))
        in_set = [c for c, v in zip(self.classes, b, strict=True) if v >= 1 - q]
        if not in_set:
            in_set = [self.classes[int(np.argmax(b))]]
        order = np.argsort(-b)
        return {"probs": {self.classes[i]: float(b[i]) for i in order}, "set": in_set,
                "raw": {self.classes[i]: float(p[i]) for i in order}, "threshold": float(1 - q),
                "pattern": miss_bucket(n_missing)}
