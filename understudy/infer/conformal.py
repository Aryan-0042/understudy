"""Split conformal prediction, CQR, Mondrian strata and Adaptive Conformal Inference.

Split conformal (the core fact): with n calibration scores s_1..s_n and a new
exchangeable score, the rank of the new score among all n+1 is uniform, so
    P(s_new <= s_(k)) = k / (n + 1),   with k = ceil((n + 1)(1 - alpha))
gives coverage >= 1 - alpha. If k > n the interval is infinite (too little data).

CQR (Romano et al. 2019): score = max(q_lo(x) - y, y - q_hi(x)); interval
[q_lo - q, q_hi + q]. Mondrian: a separate set of scores per stratum (failure
pattern x outage age), so coverage holds per stratum, not just on average.

ACI (Gibbs & Candes 2021): alpha_{t+1} = alpha_t + gamma (alpha - err_t), where
err_t = 1 if the truth fell outside. Long-run miscoverage -> alpha for any sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(s[max(k, 1) - 1])


def age_bucket(age: float | None) -> str:
    if age is None or math.isnan(age) or age >= 60:
        return "none"
    if age < 2:
        return "0-2s"
    if age < 10:
        return "2-10s"
    return "10-60s"


def miss_bucket(n_missing_others: int) -> str:
    return "miss0" if n_missing_others == 0 else ("miss1" if n_missing_others == 1 else "miss2+")


@dataclass
class ScoreTable:
    """Calibration scores per stratum, with a fallback chain to coarser strata."""

    scores: dict[str, np.ndarray] = field(default_factory=dict)
    min_n: int = 30

    def add(self, stratum: str, values: list[float] | np.ndarray) -> None:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if len(v):
            self.scores[stratum] = np.concatenate([self.scores.get(stratum, np.zeros(0)), v])

    def quantile(self, stratum: str, alpha: float, fallbacks: tuple[str, ...] = ()) -> tuple[float, str, int]:
        for s in (stratum, *fallbacks):
            arr = self.scores.get(s)
            if arr is not None and len(arr) >= self.min_n:
                return conformal_quantile(arr, alpha), s, len(arr)
        # No stratum has min_n scores (a short calibration, e.g. a phone). Split conformal is still valid with fewer:
        # its quantile is finite once n >= 1/alpha - 1 (9 at 90%), just wider and noisier. Better than a guess.
        for s in (stratum, *fallbacks):
            arr = self.scores.get(s)
            if arr is not None and len(arr):
                q = conformal_quantile(arr, alpha)
                if math.isfinite(q):
                    return q, s, len(arr)
        return math.inf, stratum, 0

    def n(self, stratum: str) -> int:
        arr = self.scores.get(stratum)
        return 0 if arr is None else len(arr)


@dataclass
class ACI:
    target_alpha: float = 0.1
    gamma: float = 0.005
    alpha: dict[str, float] = field(default_factory=dict)
    hits: dict[str, int] = field(default_factory=dict)
    total: dict[str, int] = field(default_factory=dict)

    def get(self, key: str) -> float:
        return self.alpha.get(key, self.target_alpha)

    def update(self, key: str, covered: bool) -> float:
        a = self.get(key)
        err = 0.0 if covered else 1.0
        a = a + self.gamma * (self.target_alpha - err)
        self.alpha[key] = float(min(0.5, max(0.005, a)))
        self.hits[key] = self.hits.get(key, 0) + int(covered)
        self.total[key] = self.total.get(key, 0) + 1
        return self.alpha[key]

    def running_coverage(self, key: str) -> float | None:
        n = self.total.get(key, 0)
        return None if n == 0 else self.hits[key] / n
