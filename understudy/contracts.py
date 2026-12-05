"""Core data contracts shared by every module.

Kept deliberately small and dependency-free (numpy only) so the engine stays fast.
The server converts these to JSON (see `to_dict`) and validates them against the
published schemas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any

import numpy as np

SCHEMA_VERSION = "understudy.estimate/1"


class Provenance(IntEnum):
    """Where a value came from, ordered from most to least trustworthy.

    The order forms a lattice: anything computed from several inputs takes the
    *maximum* (the least trustworthy) of its inputs. That is the "taint" rule that
    makes it impossible to launder an inferred value into an observed one.
    """

    OBSERVED = 0
    DEGRADED = 1
    STALE = 2
    AI_INFERRED = 3

    def join(self, other: Provenance) -> Provenance:
        return Provenance(max(int(self), int(other)))

    @property
    def label(self) -> str:
        return {0: "Observed", 1: "Observed · degraded", 2: "Stale", 3: "AI-inferred"}[int(self)]


def join_all(items: list[Provenance]) -> Provenance:
    out = Provenance.OBSERVED
    for p in items:
        out = out.join(p)
    return out


class SensorState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    RECOVERING = "RECOVERING"

    @property
    def usable(self) -> bool:
        """A sensor's readings are used as observations only when HEALTHY or DEGRADED."""
        return self in (SensorState.HEALTHY, SensorState.DEGRADED)

    @property
    def ros_level(self) -> int:
        """Map to ROS diagnostic_msgs levels: OK=0, WARN=1, ERROR=2, STALE=3."""
        return {"HEALTHY": 0, "DEGRADED": 1, "FAILED": 2, "RECOVERING": 3}[self.value]


@dataclass(frozen=True, slots=True)
class Packet:
    """A chunk of raw data from one sensor.

    - Sampled signals: `data` has shape (n,) and `rate` > 0; sample i is at t0 + i / rate.
    - Frames (images): `data` has shape (n, H, W) and `times` gives each frame's time.
    - Events (e.g. tachometer pulses): `data` holds event times, `rate` = 0.
    """

    sensor: str
    t0: float
    rate: float
    data: np.ndarray
    times: np.ndarray | None = None

    @property
    def t_end(self) -> float:
        if self.times is not None and len(self.times):
            return float(self.times[-1])
        if self.rate > 0:
            return self.t0 + len(self.data) / self.rate
        return self.t0


@dataclass(frozen=True, slots=True)
class Estimate:
    """One value shown to a user or API client. Immutable once created.

    Create these only through `provenance.EstimateFactory`, which enforces the
    provenance rules; constructing one directly is a bug the tests look for.
    """

    t: float
    quantity: str
    owner: str
    value: float
    lo: float
    hi: float
    unit: str
    provenance: Provenance
    reliability: float
    observed_from: tuple[str, ...]
    inferred_from: tuple[str, ...]
    age_s: float
    method: str
    stratum: str | None = None
    coverage_target: float = 0.9

    def to_dict(self) -> dict[str, Any]:
        def f(x: float) -> float | None:
            return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 6)

        return {
            "schema": SCHEMA_VERSION,
            "t": round(self.t, 3),
            "quantity": self.quantity,
            "owner": self.owner,
            "value": f(self.value),
            "interval": [f(self.lo), f(self.hi)],
            "unit": self.unit,
            "provenance": self.provenance.name,
            "provenance_label": self.provenance.label,
            "reliability": round(self.reliability, 3),
            "observed_from": list(self.observed_from),
            "inferred_from": list(self.inferred_from),
            "age_s": round(self.age_s, 2),
            "method": self.method,
            "stratum": self.stratum,
            "coverage_target": self.coverage_target,
        }


@dataclass(slots=True)
class HealthReport:
    sensor: str
    state: SensorState
    reason: str | None
    reliability: float
    quality: float
    agreement_z: float
    cusum: float
    since: float
    details: dict[str, float] = field(default_factory=dict)
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor,
            "state": self.state.value,
            "ros_level": self.state.ros_level,
            "reason": self.reason,
            "reliability": round(self.reliability, 3),
            "quality": round(self.quality, 3),
            "agreement_z": round(self.agreement_z, 2),
            "cusum": round(self.cusum, 3),
            "since": round(self.since, 2),
            "text": self.text,
            "details": {k: round(float(v), 4) for k, v in self.details.items()},
        }
