"""Datasheet-grounded device simulators ("digital twins").

Every twin is labelled SIMULATED in the UI and API. Twins know the true physical
state at every instant, which lets the benchmark measure errors even while a sensor
is "broken".

The registry maps a profile's device kind to its twin: how to build it from a script, its training scenarios,
its default demo script, and what its truth panel shows.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def twin_kind(profile: Any) -> str:
    kind = str(profile.device.get("kind", "industrial-machine"))
    return "glasses" if kind == "ar-glasses" else "machine"


def segments_from(profile: Any, spec: list[dict[str, Any]] | None) -> list[Any]:
    if twin_kind(profile) == "glasses":
        from .glasses import GSegment, demo_script
        if not spec:
            return demo_script()
        return [GSegment(float(s["duration"]), str(s["state"]), float(s.get("intensity", 1.0))) for s in spec]
    from .machine import Segment
    from .machine import demo_script as machine_demo
    if not spec:
        return machine_demo()
    return [Segment(float(s["duration"]), str(s["state"]), float(s.get("load", 0.7)), float(s.get("severity", 1.0)))
            for s in spec]


def make_twin(profile: Any, script: list[Any], seed: int, loop: bool = True) -> Any:
    if twin_kind(profile) == "glasses":
        from .glasses import GlassesTwin
        return GlassesTwin(script, seed=seed, loop=loop, face_mode=str(profile.ui.get("face_mode", "avatar")))
    from .machine import MachineTwin
    return MachineTwin(script, seed=seed, loop=loop)


def training_script(profile: Any, rng: np.random.Generator) -> list[Any]:
    if twin_kind(profile) == "glasses":
        from .glasses import training_script as glasses_training
        return glasses_training(rng)
    from ..train import (
        training_script as machine_training,  # the machine's scenarios live next to its trainer
    )
    return machine_training(rng)


def truth_dict(twin: Any) -> dict[str, Any]:
    tr = twin.truth()
    if hasattr(tr, "rpm"):
        return {"state": tr.state, "load": round(tr.load, 3), "rpm": round(tr.rpm, 2),
                "bearing_temp": round(tr.bearing_temp, 2)}
    return {"state": tr.state, "speaking": bool(tr.speaking), "partner_in_view": bool(tr.partner_in_view),
            "head_yaw": round(tr.yaw, 1), "turn_rate": round(tr.yaw_rate, 1)}
