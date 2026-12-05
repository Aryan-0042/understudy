"""Provenance enforcement and the tamper-evident audit log.

Two guarantees live here:

1. Only a health-checked, usable sensor reading can become OBSERVED or DEGRADED.
   That requires a `HealthyReading` token, and only `mint_reading` (called by the
   health monitor) can create one. Everything else must go through `inferred()` or
   `stale()`.
2. Every event is appended to a SHA-256 hash chain: h_i = H(h_{i-1} || json(e_i)).
   Editing any past event breaks every hash after it, which `verify` detects.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

from .contracts import Estimate, Provenance, SensorState


class ProvenanceError(RuntimeError):
    pass


_MINT_KEY = object()


@dataclass(frozen=True, slots=True)
class HealthyReading:
    """Proof that a sensor's reading passed the health check at time t."""

    sensor: str
    state: SensorState
    t: float
    reliability: float
    _key: object = None

    def __post_init__(self) -> None:
        if self._key is not _MINT_KEY:
            raise ProvenanceError("HealthyReading can only be minted by the health monitor (mint_reading).")
        if not self.state.usable:
            raise ProvenanceError(f"Sensor {self.sensor} is {self.state.value}; its readings cannot be observed.")


def mint_reading(sensor: str, state: SensorState, t: float, reliability: float) -> HealthyReading:
    """Called only by `health.SensorMonitor`. Raises if the sensor is not usable."""
    return HealthyReading(sensor, state, t, reliability, _MINT_KEY)


class EstimateFactory:
    """The only sanctioned way to build `Estimate` objects."""

    def __init__(self, coverage_target: float = 0.9) -> None:
        self.coverage_target = coverage_target

    def observed(self, token: HealthyReading, *, t: float, quantity: str, owner: str, value: float, unit: str,
                 interval: tuple[float, float] | None = None) -> Estimate:
        if not isinstance(token, HealthyReading):
            raise ProvenanceError("observed() requires a HealthyReading token.")
        if token.sensor != owner:
            raise ProvenanceError(f"Token for {token.sensor} cannot vouch for {owner}'s quantity {quantity}.")
        prov = Provenance.OBSERVED if token.state == SensorState.HEALTHY else Provenance.DEGRADED
        lo, hi = interval if interval is not None else (value, value)
        return Estimate(t=t, quantity=quantity, owner=owner, value=value, lo=lo, hi=hi, unit=unit, provenance=prov,
                        reliability=token.reliability, observed_from=(owner,), inferred_from=(), age_s=0.0,
                        method="sensor", stratum=None, coverage_target=self.coverage_target)

    def stale(self, *, t: float, quantity: str, owner: str, value: float, unit: str, age_s: float,
              reliability: float) -> Estimate:
        if age_s >= 1.0:
            raise ProvenanceError("A value older than 1 s must be re-estimated, not shown as stale.")
        return Estimate(t=t, quantity=quantity, owner=owner, value=value, lo=value, hi=value, unit=unit,
                        provenance=Provenance.STALE, reliability=reliability, observed_from=(), inferred_from=(owner,),
                        age_s=age_s, method="last-value", stratum=None, coverage_target=self.coverage_target)

    def inferred(self, *, t: float, quantity: str, owner: str, value: float, lo: float, hi: float, unit: str,
                 inferred_from: tuple[str, ...], age_s: float, method: str, stratum: str,
                 reliability: float) -> Estimate:
        if not inferred_from:
            raise ProvenanceError("An AI-inferred value must name what it was inferred from.")
        if owner in inferred_from:
            raise ProvenanceError(f"{quantity} cannot be inferred from its own failed sensor {owner}.")
        if not (lo <= value <= hi) and not any(math.isnan(x) for x in (lo, value, hi)):
            lo, hi = min(lo, value), max(hi, value)
        return Estimate(t=t, quantity=quantity, owner=owner, value=value, lo=lo, hi=hi, unit=unit,
                        provenance=Provenance.AI_INFERRED, reliability=reliability, observed_from=(),
                        inferred_from=tuple(inferred_from), age_s=age_s, method=method, stratum=stratum,
                        coverage_target=self.coverage_target)


def _canon(obj: Any) -> bytes:
    def default(o: Any) -> Any:
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=default).encode()


class AuditLog:
    """Append-only, hash-chained event log (tamper-evident, not tamper-proof)."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.genesis = hashlib.sha256(b"understudy-genesis|" + run_id.encode()).hexdigest()
        self.entries: list[dict[str, Any]] = []

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else self.genesis

    def append(self, event: dict[str, Any]) -> str:
        prev = self.head
        h = hashlib.sha256(prev.encode() + _canon(event)).hexdigest()
        self.entries.append({"i": len(self.entries), "event": event, "prev": prev, "hash": h})
        return h

    @staticmethod
    def verify(entries: list[dict[str, Any]], genesis: str) -> tuple[bool, int | None]:
        prev = genesis
        for i, e in enumerate(entries):
            h = hashlib.sha256(prev.encode() + _canon(e["event"])).hexdigest()
            if e["prev"] != prev or e["hash"] != h:
                return False, i
            prev = h
        return True, None
