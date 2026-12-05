"""Load and validate device profiles (YAML)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .features import REGISTRY, feature_names


@dataclass
class SensorSpec:
    id: str
    label: str
    modality: str
    window_s: float
    timeout_s: float
    rate_hz: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)
    spec: str = ""


@dataclass
class QuantitySpec:
    id: str
    owner: str
    feature: str
    unit: str
    label: str


@dataclass
class PhysicsRule:
    quantity: str
    rule: str
    needs: list[str]


@dataclass
class Profile:
    name: str
    device: dict[str, Any]
    tick_hz: float
    sensors: list[SensorSpec]
    quantities: list[QuantitySpec]
    physics: list[PhysicsRule]
    states: list[str]
    faults: dict[str, list[str]]
    ui: dict[str, Any]
    # Engine options. crosscheck_normal_states: pause cross-sensor CUSUM while the condition model is >= 90% sure the
    # machine is in none of these states (a machine anomaly changes how sensors relate; it is not a sensor fault).
    # residual_baseline_tau_s: learn a slow offset of each cross-check residual (only while trusted) and subtract it.
    engine: dict[str, Any] = field(default_factory=dict)

    @property
    def sensor_ids(self) -> list[str]:
        return [s.id for s in self.sensors]

    def sensor(self, sid: str) -> SensorSpec:
        for s in self.sensors:
            if s.id == sid:
                return s
        raise KeyError(sid)

    def quantity(self, qid: str) -> QuantitySpec:
        for q in self.quantities:
            if q.id == qid:
                return q
        raise KeyError(qid)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.name, "device": self.device, "tick_hz": self.tick_hz,
            "sensors": [{"id": s.id, "label": s.label, "modality": s.modality, "rate_hz": s.rate_hz, "spec": s.spec}
                        for s in self.sensors],
            "quantities": [{"id": q.id, "owner": q.owner, "unit": q.unit, "label": q.label} for q in self.quantities],
            "states": self.states, "faults": self.faults, "ui": self.ui, "engine": self.engine,
        }


class ProfileError(ValueError):
    pass


def load_profile(path: str | Path) -> Profile:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        sensors = [SensorSpec(id=s["id"], label=s.get("label", s["id"]), modality=s["modality"],
                              window_s=float(s.get("window_s", 1.0)), timeout_s=float(s.get("timeout_s", 0.75)),
                              rate_hz=float(s.get("rate_hz", 0.0)), config=dict(s.get("config", {})),
                              spec=s.get("spec", "")) for s in raw["sensors"]]
        quantities = [QuantitySpec(id=q["id"], owner=q["owner"], feature=q["feature"], unit=q.get("unit", ""),
                                   label=q.get("label", q["id"])) for q in raw["quantities"]]
        physics = [PhysicsRule(p["quantity"], p["rule"], list(p.get("needs", []))) for p in raw.get("physics", [])]
        prof = Profile(name=raw["profile"], device=raw.get("device", {}), tick_hz=float(raw.get("tick_hz", 4)),
                       sensors=sensors, quantities=quantities, physics=physics,
                       states=[str(s) for s in raw.get("states", [])],
                       faults=dict(raw.get("faults", {})), ui=dict(raw.get("ui", {})),
                       engine=dict(raw.get("engine", {})))
    except KeyError as e:
        raise ProfileError(f"Profile {path} is missing field {e}") from e
    _validate(prof)
    return prof


def _validate(p: Profile) -> None:
    ids = p.sensor_ids
    if len(set(ids)) != len(ids):
        raise ProfileError("Duplicate sensor ids")
    for s in p.sensors:
        if s.modality not in REGISTRY:
            raise ProfileError(f"Sensor {s.id}: unknown modality '{s.modality}'")
    for q in p.quantities:
        if q.owner not in ids:
            raise ProfileError(f"Quantity {q.id}: owner '{q.owner}' is not a sensor")
    modality = {s.id: s.modality for s in p.sensors}
    for q in p.quantities:
        if q.feature not in feature_names(modality[q.owner]):
            raise ProfileError(f"Quantity {q.id}: sensor '{q.owner}' ({modality[q.owner]}) has no feature '{q.feature}'; "
                               f"it has {sorted(feature_names(modality[q.owner]))}")
    from .infer.estimators import PHYSICS, PHYSICS_REQUIRES
    for r in p.physics:
        if r.quantity not in [q.id for q in p.quantities]:
            raise ProfileError(f"Physics rule for unknown quantity {r.quantity}")
        if r.rule not in PHYSICS:
            raise ProfileError(f"Unknown physics rule '{r.rule}'; known: {sorted(PHYSICS)}")
        for need in PHYSICS_REQUIRES[r.rule]:
            sid, feat = need.split(".", 1)
            if sid not in modality or feat not in feature_names(modality[sid]):
                raise ProfileError(f"Physics rule '{r.rule}' reads '{need}', which this profile does not provide "
                                   f"(sensor ids must match)")
    if any(s in ("False", "True") for s in p.states):
        raise ProfileError("A state name parsed as a boolean (YAML reads OFF/ON/YES/NO as booleans). Quote it.")
