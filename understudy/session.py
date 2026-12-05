"""A session: a data source (twin, recorded table, live phone, recorded packets) -> fault injector -> engine.

Flight recorder: sources and the fault injector are deterministic given their spec and seed, and the engine reads
no clock except to measure its own latency. So a session is fully described by (profile, bundle, source spec, seed,
run_id, timed actions). Session.tape() writes that down; Replayer re-runs it and must reproduce the same audit
chain, hash for hash.
"""

from __future__ import annotations

import base64
import hashlib
import math
from collections.abc import Iterator
from typing import Any, Protocol

import numpy as np

from .buffers import SensorBuffer
from .contracts import Packet
from .engine import Engine
from .faults import LABELS, FaultInjector
from .features import extract
from .profiles import Profile
from .train import Bundle

TAPE_SCHEMA = "understudy.tape/1"


class Source(Protocol):
    t: float

    def step(self, dt: float) -> list[Packet]: ...


def fault_scales(profile: Profile, bundle: Bundle) -> dict[str, float]:
    """Training-data spread of each slow scalar sensor (rate <= 10 Hz), used to size injected faults."""
    out = {}
    for s in profile.sensors:
        if s.modality != "scalar" or s.rate_hz > 10:
            continue
        q = next((q for q in profile.quantities if q.owner == s.id), None)
        if q is not None and s.config.get("column") is not None:      # recorded-data sensors only
            out[s.id] = float(bundle.quantities[q.id].prior[1])
    return out


class Session:
    """Common session logic; subclasses provide the source, its truth panel and its tape spec."""

    mode = "SIMULATED"
    warmup_s = 2.5

    def __init__(self, profile: Profile, bundle: Bundle, source: Source, seed: int, run_id: str) -> None:
        self.profile = profile
        self.bundle = bundle
        self.source = source
        self.seed, self.run_id = seed, run_id
        self.injector = FaultInjector(seed=seed, scales=fault_scales(profile, bundle))
        self.engine = Engine(profile, bundle, run_id=run_id)
        self.dt = 1.0 / profile.tick_hz
        self.steps = 0
        self.actions: list[dict[str, Any]] = []
        self._view_sensor = next((x.id for x in profile.sensors if x.modality == "camera"), None)
        # The same packets BEFORE any injected fault, for the UI only: what a broken sensor would really have read.
        # The engine never sees these buffers.
        self.shadow = {x.id: SensorBuffer(x) for x in profile.sensors}
        # warm-up so every window is full before the first tick
        for _ in range(int(round(self.warmup_s / self.dt))):
            for p in self.source.step(self.dt):
                self._shadow_push(p)
                self.engine.push(p)

    @property
    def t(self) -> float:
        return self.source.t

    def truth(self) -> dict[str, Any] | None:
        return None

    def source_spec(self) -> dict[str, Any]:
        raise NotImplementedError

    def _shadow_push(self, p: Packet) -> None:
        if p.sensor in self.shadow:
            self.shadow[p.sensor].push(p)

    def actual(self) -> dict[str, float]:
        """For each reading whose sensor has an injected fault: the value the sensor really gave (computed the same way
        from the packets before the fault). Shown next to the engine's estimate; never given to the engine."""
        out: dict[str, float] = {}
        faulty = {f.sensor for f in self.injector.active(self.t)}
        for s in self.profile.sensors:
            if s.id not in faulty:
                continue
            qs = [q for q in self.profile.quantities if q.owner == s.id]
            if not qs:
                continue
            v, _ = extract(s.modality, self.shadow[s.id].window(self.t), s.config)
            for q in qs:
                x = v.get(q.feature)
                if x is not None and math.isfinite(x):
                    out[q.id] = round(float(x), 6)
        return out

    def step(self) -> dict[str, Any]:
        frame = None
        for p in self.source.step(self.dt):
            self._shadow_push(p)
            out = self.injector.apply(p)
            if out is not None:
                self.engine.push(out)
                if out.data.ndim == 3 and len(out.data) and self._view_sensor == out.sensor:
                    frame = out.data[-1]
        tick = self.engine.tick(self.t)
        if self._view_sensor is not None:
            # What the camera delivered to the engine this tick (after any injected fault), for the UI only.
            tick["view"] = None if frame is None else {
                "sensor": self._view_sensor, "w": int(frame.shape[1]), "h": int(frame.shape[0]),
                "gray_b64": base64.b64encode(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).decode("ascii")}
        self.steps += 1
        tick["mode"] = self.mode
        tick["step"] = self.steps
        tr = self.truth()
        if tr is not None:
            tick["truth"] = tr
        tick["faults"] = [{"id": f.id, "sensor": f.sensor, "kind": f.kind, "label": LABELS[f.kind],
                           "since": round(f.t_start, 2)} for f in self.injector.active(self.t)]
        if tick["faults"]:
            tick["actual"] = self.actual()
        return tick

    def inject(self, sensor: str, kind: str, duration_s: float = math.inf, severity: float = 1.0) -> dict[str, Any]:
        self.actions.append({"step": self.steps, "op": "inject", "sensor": sensor, "kind": kind,
                             "duration_s": None if math.isinf(duration_s) else duration_s, "severity": severity})
        f = self.injector.add(sensor, kind, self.t, duration_s, severity)
        self.engine.log_event("fault_injected", sensor=sensor, kind=kind, label=LABELS[kind], fault_id=f.id)
        return {"id": f.id, "sensor": sensor, "kind": kind}

    def clear(self, sensor: str | None = None) -> int:
        self.actions.append({"step": self.steps, "op": "clear", "sensor": sensor})
        ended = self.injector.clear(sensor, self.t)
        for f in ended:
            self.engine.log_event("fault_cleared", sensor=f.sensor, kind=f.kind, fault_id=f.id)
        return len(ended)

    def tape(self) -> dict[str, Any]:
        return {"schema": TAPE_SCHEMA, "profile": self.profile.name,
                "bundle_sha256": self.bundle.manifest.get("sha256"), "seed": self.seed, "run_id": self.run_id,
                "source": self.source_spec(), "steps": self.steps, "actions": list(self.actions),
                "audit_head": self.engine.audit.head, "audit_entries": len(self.engine.audit.entries)}


class TwinSession(Session):
    """A datasheet-grounded digital twin (pump-motor, AR glasses, ...), chosen by the profile's device kind."""

    mode = "SIMULATED"

    def __init__(self, profile: Profile, bundle: Bundle, seed: int = 42, run_id: str = "twin",
                 machine: list[dict[str, Any]] | None = None) -> None:
        from .sim import make_twin, segments_from
        self.machine = machine
        self.twin = make_twin(profile, segments_from(profile, machine), seed=seed)
        super().__init__(profile, bundle, self.twin, seed, run_id)

    def truth(self) -> dict[str, Any]:
        from .sim import truth_dict
        return truth_dict(self.twin)

    def control(self, yaw_rate: float, seconds: float) -> dict[str, Any]:
        """Wearer turns their head (glasses twin). Recorded on the tape like a fault action."""
        if not hasattr(self.twin, "control"):
            raise ValueError("This device has no head to turn")
        yaw_rate, seconds = float(max(-120.0, min(120.0, yaw_rate))), float(max(0.0, min(5.0, seconds)))
        self.actions.append({"step": self.steps, "op": "control", "yaw_rate": yaw_rate, "seconds": seconds})
        self.twin.control(yaw_rate, seconds)
        return {"yaw_rate": yaw_rate, "seconds": seconds}

    def source_spec(self) -> dict[str, Any]:
        return {"kind": "twin", "machine": self.machine}


DATASETS: dict[str, Any] = {}


def dataset_tables(name: str) -> list[Any]:
    """Load a registered dataset's sessions (cached in memory)."""
    if name not in DATASETS:
        if name == "skab":
            from .ingest.tabular import skab_sessions
            DATASETS[name] = skab_sessions()
        else:
            raise ValueError(f"Unknown dataset {name}")
    return DATASETS[name]


class TableSession(Session):
    """Recorded real data played back in time order. The truth panel shows the dataset's own labels."""

    mode = "RECORDED"
    warmup_s = 5.0

    def __init__(self, profile: Profile, bundle: Bundle, dataset: str, tables: list[str], seed: int = 42,
                 run_id: str = "table") -> None:
        from .ingest.tabular import TableSource
        by_name = {tb.name: tb for tb in dataset_tables(dataset)}
        missing = [n for n in tables if n not in by_name]
        if missing:
            raise ValueError(f"Dataset {dataset} has no sessions {missing}")
        self.dataset, self.table_names = dataset, list(tables)
        cols = {s.id: str(s.config["column"]) for s in profile.sensors}
        self.table_source = TableSource([by_name[n] for n in tables], cols)
        super().__init__(profile, bundle, self.table_source, seed, run_id)

    def truth(self) -> dict[str, Any]:
        return {**self.table_source.truth(), "dataset": self.dataset}

    def source_spec(self) -> dict[str, Any]:
        return {"kind": "table", "dataset": self.dataset, "tables": self.table_names}


class LiveSession(Session):
    """A real phone streaming its sensors. Every delivered packet is recorded (up to 5 min) so the session can be
    taped and replayed exactly, like a twin."""

    mode = "LIVE"
    warmup_s = 0.0

    def __init__(self, profile: Profile, bundle: Bundle, link: Any, seed: int = 42, run_id: str = "live",
                 clock: Any = None) -> None:
        from .ingest.live import LiveSource, PhoneFrame
        frame = PhoneFrame.from_config(profile.sensor("imu").config) if "imu" in profile.sensor_ids else PhoneFrame()
        self.live = LiveSource(link, frame, clock=clock)
        super().__init__(profile, bundle, self.live, seed, run_id)

    def close(self) -> None:
        self.live.close()

    def source_spec(self) -> dict[str, Any]:
        from .ingest.live import recording_path
        if self.live.rec.full:
            raise ValueError("This live session ran past the 5-minute recording limit, so it cannot be taped.")
        sha = self.live.rec.save(recording_path(self.run_id))
        return {"kind": "packets", "recording": self.run_id, "sha256": sha,
                "note": "Replays only on the computer that recorded it: the packets are kept in data/live/ there."}


class PacketSession(Session):
    """Replays a recorded live session: the same packets reach the engine at the same steps."""

    mode = "RECORDED"
    warmup_s = 0.0

    def __init__(self, profile: Profile, bundle: Bundle, recording: str, sha256: str | None, seed: int = 42,
                 run_id: str = "packets") -> None:
        from .ingest.live import PacketSource, Recording, recording_path
        self.recording, self.sha256 = recording, sha256
        super().__init__(profile, bundle, PacketSource(Recording.load(recording_path(recording), sha256)), seed, run_id)

    def source_spec(self) -> dict[str, Any]:
        return {"kind": "packets", "recording": self.recording, "sha256": self.sha256}


def session_from_spec(spec: dict[str, Any] | None, profile: Profile, bundle: Bundle, seed: int, run_id: str) -> Session:
    spec = spec or {"kind": "twin"}
    if spec.get("kind", "twin") == "twin":
        return TwinSession(profile, bundle, seed=seed, run_id=run_id, machine=spec.get("machine"))
    if spec["kind"] == "table":
        return TableSession(profile, bundle, str(spec["dataset"]), list(spec["tables"]), seed=seed, run_id=run_id)
    if spec["kind"] == "packets":
        return PacketSession(profile, bundle, str(spec["recording"]), spec.get("sha256"), seed=seed, run_id=run_id)
    raise ValueError(f"Unknown source kind {spec['kind']}")


def apply_action(s: Session, a: dict[str, Any]) -> None:
    if a["op"] == "inject":
        d = a.get("duration_s")
        s.inject(a["sensor"], a["kind"], math.inf if d is None else float(d), float(a.get("severity", 1.0)))
    elif a["op"] == "clear":
        s.clear(a.get("sensor"))
    elif a["op"] == "control" and isinstance(s, TwinSession):
        s.control(float(a["yaw_rate"]), float(a["seconds"]))
    else:
        raise ValueError(f"Unknown tape action {a['op']}")


def validate_tape(tape: dict[str, Any], profile: Profile) -> None:
    """Check an uploaded tape against the device profile before replaying it, so a bad tape is rejected with a reason
    instead of failing halfway through the replay. Raises ValueError."""
    def num(x: Any, lo: float, hi: float, what: str) -> None:
        if not isinstance(x, (int, float)) or isinstance(x, bool) or not (lo <= float(x) <= hi):
            raise ValueError(f"Tape: {what} must be a number in [{lo}, {hi}], got {x!r}")

    steps = tape.get("steps")
    num(steps, 0, 200_000, "steps")
    sensors = set(profile.sensor_ids)
    for i, a in enumerate(tape.get("actions") or []):
        if not isinstance(a, dict):
            raise ValueError(f"Tape: action {i} is not an object")
        num(a.get("step"), 0, steps, f"action {i} step")
        op = a.get("op")
        if op == "inject":
            if a.get("sensor") not in sensors:
                raise ValueError(f"Tape: action {i} injects into unknown sensor {a.get('sensor')!r}")
            if a.get("kind") not in LABELS:
                raise ValueError(f"Tape: action {i} has unknown fault kind {a.get('kind')!r}")
            num(a.get("severity", 1.0), 0.1, 5.0, f"action {i} severity")
            if a.get("duration_s") is not None:
                num(a["duration_s"], 0.0, 86_400, f"action {i} duration")
        elif op == "clear":
            if a.get("sensor") is not None and a["sensor"] not in sensors:
                raise ValueError(f"Tape: action {i} clears unknown sensor {a['sensor']!r}")
        elif op == "control":
            num(a.get("yaw_rate"), -120, 120, f"action {i} yaw_rate")
            num(a.get("seconds"), 0, 5, f"action {i} seconds")
        else:
            raise ValueError(f"Tape: action {i} has unknown op {op!r}")
    spec = tape.get("source") or {"kind": "twin", "machine": tape.get("machine")}
    if not isinstance(spec, dict) or spec.get("kind", "twin") not in ("twin", "table", "packets"):
        raise ValueError("Tape: unknown source kind")
    machine = spec.get("machine")
    if machine is not None:
        if not isinstance(machine, list) or not 1 <= len(machine) <= 200:
            raise ValueError("Tape: machine script must be a list of 1 to 200 segments")
        for j, seg in enumerate(machine):
            if not isinstance(seg, dict) or seg.get("state") not in profile.states:
                raise ValueError(f"Tape: machine segment {j} has a state this device does not have")
            num(seg.get("duration"), 0.1, 86_400, f"machine segment {j} duration")


class Replayer:
    """Re-runs a recorded session tick by tick; produces the same ticks as the original (latency aside)."""

    def __init__(self, tape: dict[str, Any], profile: Profile, bundle: Bundle) -> None:
        if tape.get("schema") != TAPE_SCHEMA:
            raise ValueError("Not an Understudy tape")
        validate_tape(tape, profile)
        if tape.get("profile") not in (None, profile.name):
            raise ValueError(f"Tape is for profile {tape.get('profile')}, not {profile.name}")
        want = tape.get("bundle_sha256")
        if want and want != bundle.manifest.get("sha256"):
            raise ValueError("Tape was recorded with a different trained bundle; replay would not match")
        self.tape = tape
        spec = tape.get("source") or {"kind": "twin", "machine": tape.get("machine")}
        self.session = session_from_spec(spec, profile, bundle, int(tape["seed"]), str(tape["run_id"]))
        self.dt = self.session.dt
        self.acts = sorted(tape.get("actions", []), key=lambda a: a["step"])
        self.i = 0
        self.end = int(tape["steps"])

    @property
    def done(self) -> bool:
        return self.session.steps >= self.end

    def _apply_due(self, upto: int) -> None:
        while self.i < len(self.acts) and self.acts[self.i]["step"] <= upto:
            apply_action(self.session, self.acts[self.i])
            self.i += 1

    def step(self) -> dict[str, Any] | None:
        if self.done:
            self._apply_due(10**12)  # actions recorded after the last tick
            return None
        self._apply_due(self.session.steps)
        tick = self.session.step()
        tick["mode"] = "REPLAY"
        last = self.session.steps >= self.end
        if last:
            self._apply_due(10**12)  # include actions recorded after the final tick, as the original did
        # On the final step, compare the FULL audit-chain head with the original's (the tick carries a short head).
        tick["replay"] = {"step": self.session.steps, "of": self.end, "original_head": self.tape.get("audit_head"),
                          "matches": (self.session.engine.audit.head == self.tape.get("audit_head")) if last else None}
        return tick


def replay(tape: dict[str, Any], profile: Profile, bundle: Bundle) -> Iterator[dict[str, Any]]:
    r = Replayer(tape, profile, bundle)
    while (tick := r.step()) is not None:
        yield tick
    r.step()
    replay.last = r  # type: ignore[attr-defined]


def seed_from(text: str) -> int:
    """Stable seed from a string (Python's hash() is randomised per process)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 100_000
