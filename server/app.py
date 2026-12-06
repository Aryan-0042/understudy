"""HTTP + WebSocket API for Understudy.

Run:  uv run uvicorn server.app:app --port 8000
Docs: http://localhost:8000/docs (OpenAPI, generated)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import secrets
import socket
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import orjson
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from understudy import __version__
from understudy.faults import KINDS
from understudy.ingest.live import LiveLink, LiveSource
from understudy.profiles import Profile, load_profile
from understudy.provenance import AuditLog
from understudy.session import LiveSession, Replayer, seed_from, session_from_spec
from understudy.story import Story, StoryRunner, all_stories, apply_chapter
from understudy.train import Bundle

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("understudy")
DEVICES: dict[str, dict[str, Any]] = {
    "pump-motor-twin": {"profile": ROOT / "profiles/pump-motor-twin.yaml", "bundle": ROOT / "artifacts/pump-motor-twin",
                        "source": "SIMULATED", "title": "Pump-motor twin",
                        "spec": {"kind": "twin"}},
    "ar-glasses-twin": {"profile": ROOT / "profiles/ar-glasses-twin.yaml", "bundle": ROOT / "artifacts/ar-glasses-twin",
                        "source": "SIMULATED", "title": "AR glasses twin", "spec": {"kind": "twin"}},
    # Real recordings (SKAB, GPL-3.0, fetched by scripts/get_skab.py). Sessions replay HELD-OUT recordings only.
    "skab-pump": {"profile": ROOT / "profiles/skab-pump.yaml", "bundle": ROOT / "artifacts/skab-pump",
                  "source": "REAL DATA", "title": "SKAB water-circulation testbed",
                  "spec": {"kind": "table", "dataset": "skab", "tables": None}},
    # A real phone, paired by code. Its profile is written by calibration; until then the base profile is listed.
    "phone-live": {"profile": ROOT / "artifacts/phone-live/profile.yaml", "base_profile": ROOT / "profiles/phone-live.yaml",
                   "bundle": ROOT / "artifacts/phone-live", "source": "LIVE", "title": "Your phone, live",
                   "spec": {"kind": "live"}},
    # You, through this computer's webcam + a browser face tracker + microphone. Calibrated like the phone.
    "webcam-live": {"profile": ROOT / "artifacts/webcam-live/profile.yaml", "base_profile": ROOT / "profiles/webcam-live.yaml",
                    "bundle": ROOT / "artifacts/webcam-live", "source": "LIVE", "title": "You, live (webcam)",
                    "spec": {"kind": "live"}},
}


def profile_path(device: str) -> Path:
    d = DEVICES[device]
    p = Path(d["profile"])
    return p if p.exists() or "base_profile" not in d else Path(d["base_profile"])


def device_spec(device: str) -> dict[str, Any]:
    spec = dict(DEVICES[device]["spec"])
    if spec["kind"] == "table" and spec.get("tables") is None:
        from understudy.onboard import SKAB_SPLIT
        spec["tables"] = SKAB_SPLIT["test"]
    return spec


def clean(x: Any) -> Any:
    """Make a tick JSON-safe: non-finite floats become null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


class Live:
    """One running session: steps in real time and fans ticks out to WebSocket clients.

    Sources: a twin (optionally driven by a story) or a replay of a recorded tape."""

    def __init__(self, sid: str, device: str, profile: Profile, bundle: Bundle, speed: float = 1.0,
                 story: Story | None = None, seed: int | None = None, replayer: Replayer | None = None,
                 link: LiveLink | None = None) -> None:
        self.id, self.device = sid, device
        self.replayer = replayer
        self.link = link
        if replayer is not None:
            self.session = replayer.session
        elif link is not None:
            self.session = LiveSession(profile, bundle, link, seed=seed if seed is not None else seed_from(sid), run_id=sid,
                                       clock=time.monotonic)   # real elapsed time, see LiveSource
            speed = 1.0                       # real time only
        else:
            spec = device_spec(device)
            if story is not None:
                spec = {**spec, "machine": story.machine}
            self.session = session_from_spec(spec, profile, bundle, seed if seed is not None else seed_from(sid), sid)
        self.runner = StoryRunner(story, self.session.t, hold=True) if story else None
        self.profile = profile
        self.speed = speed
        self.latest: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.clients: set[WebSocket] = set()
        self.task: asyncio.Task | None = None
        self.paused = False
        self.lock = threading.Lock()  # one writer at a time: stepping vs. fault injection
        self.created = time.time()
        self.last_seen = time.time()
        self.error: str | None = None

    @property
    def kind(self) -> str:
        return "replay" if self.replayer else "story" if self.runner else "phone" if self.link else "live"

    def close(self) -> None:
        if self.task:
            self.task.cancel()
        if isinstance(self.session, LiveSession):
            self.session.close()

    def _step(self) -> dict[str, Any] | None:
        with self.lock:
            return self._step_locked()

    def _step_locked(self) -> dict[str, Any] | None:
        if self.replayer is not None:
            return self.replayer.step()
        if self.runner is not None:
            for ch in self.runner.advance(self.session.t):
                apply_chapter(self.session, ch)
        tick = self.session.step()
        if self.runner is not None:
            tick["story"] = self.runner.state(self.session.t)
            if tick["story"]["ready"]:
                self.paused = True   # wait for the viewer's Next; resumes in story_control()
        return tick

    async def run(self) -> None:
        """Step in real time until cancelled. A failure is logged, shown to every viewer and reported by /v1/healthz,
        instead of freezing the stream silently."""
        log.info("session %s started: %s (%s)", self.id, self.device, self.kind)
        try:
            await self._run()
        except asyncio.CancelledError:
            log.info("session %s stopped", self.id)
            raise
        except Exception as e:  # noqa: BLE001 - any failure must reach the viewers and the log
            self.error = f"{type(e).__name__}: {e}"
            log.exception("session %s failed at step %s", self.id, getattr(self.session, "steps", "?"))
            for ws in list(self.clients):
                try:
                    await asyncio.wait_for(ws.send_json({"type": "error", "message": self.error}), 1.0)
                except Exception:  # noqa: BLE001 - the viewer is gone; nothing else to tell it
                    pass

    async def _run(self) -> None:
        dt = self.session.dt
        nxt = time.perf_counter()
        while True:
            if not self.paused:
                raw = await asyncio.to_thread(self._step)
                if raw is None:          # replay finished: hold the last frame
                    self.paused = True
                    continue
                tick = clean(raw)
                self.latest = tick
                if self.link is not None:
                    self.link.verdict = verdict_of(tick)
                self.history.append({"t": tick["t"], "estimates": {e["quantity"]: [e["value"], *e["interval"], e["provenance"]]
                                                                 for e in tick["estimates"]},
                                     "health": {h["sensor"]: h["state"] for h in tick["health"]}})
                if len(self.history) > 480:
                    self.history = self.history[-480:]
                dead = []
                for ws in list(self.clients):
                    try:   # a stalled viewer must not hold up the session for everyone else
                        await asyncio.wait_for(ws.send_json(tick), SEND_TIMEOUT_S)
                    except Exception:  # noqa: BLE001 - timeout or closed socket: drop this viewer
                        dead.append(ws)
                for ws in dead:
                    self.clients.discard(ws)
                    log.info("session %s: dropped a viewer that stopped reading", self.id)
            nxt += dt / self.speed
            await asyncio.sleep(max(0.0, nxt - time.perf_counter()))


SEND_TIMEOUT_S = 0.5


def verdict_of(tick: dict[str, Any]) -> dict[str, Any]:
    """What the phone shows about itself: each sensor's state, and how each quantity is currently known."""
    return {"t": tick["t"], "step": tick.get("step"),
            "health": [{k: h[k] for k in ("sensor", "state", "reason", "text")} for h in tick["health"]],
            "estimates": [{"quantity": e["quantity"], "value": e["value"], "unit": e["unit"],
                           "provenance": e["provenance"], "method": e["method"]} for e in tick["estimates"]]}


SESSIONS: dict[str, Live] = {}
CACHE: dict[str, tuple[Profile, Bundle]] = {}
LINKS: dict[str, LiveLink] = {}


def device_assets(device: str) -> tuple[Profile, Bundle]:
    if device not in DEVICES:
        raise HTTPException(404, f"Unknown device '{device}'. Known: {sorted(DEVICES)}")
    if device not in CACHE:
        d = DEVICES[device]
        if not (Path(d["bundle"]) / "bundle.pkl").exists() or not Path(d["profile"]).exists():
            hint = ("Calibrate the phone first (pair it, then Calibrate)." if d["spec"]["kind"] == "live"
                    else "Run: uv run python -m understudy.train")
            raise HTTPException(503, f"No trained bundle for {device}. {hint}")
        CACHE[device] = (load_profile(d["profile"]), Bundle.load(d["bundle"]))
    return CACHE[device]


async def reaper() -> None:
    while True:
        await asyncio.sleep(30)
        for sid, live in list(SESSIONS.items()):
            if not live.clients and time.time() - live.last_seen > 600:
                live.close()
                SESSIONS.pop(sid, None)
        for code, link in list(LINKS.items()):
            if not link.connected and not link.subs and time.time() - link.last_activity > 1800:
                LINKS.pop(code, None)
                log.info("link %s removed after 30 idle minutes", code)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    task = asyncio.create_task(reaper())
    yield
    task.cancel()
    for live in SESSIONS.values():
        live.close()



class ORJSONResponse(Response):
    """JSON via orjson, numpy values included (what fastapi.responses.ORJSONResponse does; that one is deprecated)."""
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return orjson.dumps(content, option=orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY)


app = FastAPI(title="Understudy API", version=__version__, default_response_class=ORJSONResponse, lifespan=lifespan,
              description="Universal missing-sensor engine. Every value carries provenance: OBSERVED, DEGRADED, "
                          "STALE or AI_INFERRED.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> Response:
    """The default handler fails (500) on a NaN in the request, because it cannot write NaN as JSON; orjson writes null."""
    return ORJSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


class CreateSession(BaseModel):
    device: str = "pump-motor-twin"
    speed: float = Field(1.0, ge=0.25, le=8.0)
    story: str | None = None
    seed: int | None = Field(None, ge=0, le=10_000_000)
    link: str | None = Field(None, max_length=12)      # phone pairing code (live devices)


class Tape(BaseModel):
    model_config = {"extra": "allow"}
    schema_: str = Field(alias="schema")
    profile: str
    seed: int
    run_id: str
    steps: int = Field(ge=0, le=200_000)
    actions: list[dict[str, Any]] = Field(max_length=10_000)


class FaultIn(BaseModel):
    sensor: str
    kind: str
    duration_s: float | None = Field(None, gt=0, le=86_400)   # None = until cleared
    severity: float = Field(1.0, ge=0.1, le=5.0)


def get_live(sid: str) -> Live:
    if sid not in SESSIONS:
        raise HTTPException(404, "No such session")
    live = SESSIONS[sid]
    live.last_seen = time.time()
    return live


@app.get("/v1/healthz")
def healthz() -> dict[str, Any]:
    failed = {sid: live.error for sid, live in SESSIONS.items() if live.error}
    return {"ok": not failed, "version": __version__, "sessions": len(SESSIONS), "failed_sessions": failed}


@app.get("/v1/devices")
def devices() -> list[dict[str, Any]]:
    out = []
    for k, d in DEVICES.items():
        pp = profile_path(k)
        if not pp.exists():
            continue          # e.g. SKAB not onboarded on this machine
        prof = load_profile(pp)
        out.append({"id": k, "title": d["title"], "source": d["source"], "profile": prof.to_dict(),
                    "trained": (Path(d["bundle"]) / "bundle.pkl").exists() and Path(d["profile"]).exists(),
                    "readiness": (Path(d["bundle"]) / "readiness.json").exists(),
                    "calibration": (Path(d["bundle"]) / "calibration.json").exists()})
    return out


@app.get("/v1/devices/{device}/readiness")
def readiness(device: str) -> Any:
    if device not in DEVICES:
        raise HTTPException(404, "Unknown device")
    f = Path(DEVICES[device]["bundle"]) / "readiness.json"
    if not f.exists():
        raise HTTPException(404, "No readiness report for this device (run: uv run python -m understudy.onboard skab)")
    return ORJSONResponse(content=json.loads(f.read_text(encoding="utf-8")))


@app.get("/v1/evaluation")
def evaluation() -> dict[str, Any]:
    """Everything the How-it-works page charts, read from the result files in artifacts/ (nothing typed by hand)."""
    art = ROOT / "artifacts"

    def load(p: Path) -> Any:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    bench = {}
    for name in ("run1", "run2"):
        b = load(art / f"benchmark-{name}.json")
        if b:
            bench[name] = {"setup": b["setup"], "all": b["all"],
                           "by_device": {d: {k: v for k, v in s.items() if k != "collateral"} for d, s in b["by_device"].items()}}
    agent = load(art / "agent-eval.json")
    agent_gemini = load(art / "agent-eval-gemini.json")
    skab = load(art / "skab-pump" / "readiness.json")
    models = {}
    for d in ("pump-motor-twin", "ar-glasses-twin", "skab-pump"):
        m = load(art / d / "manifest.json")
        if m:
            models[d] = {"state_accuracy": m.get("state_accuracy_all_sensors"), "train_windows": m.get("train_windows"),
                         "calibration_windows": m.get("calibration_windows"), "train_seconds": m.get("train_seconds"),
                         "quantities": {q: {"nmae": v.get("nmae_all_others"), "physics": v.get("physics_rules", [])}
                                        for q, v in m.get("quantities", {}).items()}}
    return {"benchmark": bench, "agent": agent["summary"] if agent else None,
            "agent_gemini": agent_gemini["summary"] if agent_gemini else None, "models": models,
            "skab": None if not skab else {
                "history": skab.get("history", []), "inferability": skab.get("inferability", []),
                "false_alarms": {k: skab["false_alarms"].get(k) for k in ("per_hour", "hours", "false_alarms")},
                "detection": skab["detection"]["summary"], "condition": skab.get("condition")}}


@app.get("/v1/devices/{device}/manifest")
def manifest(device: str) -> dict[str, Any]:
    _, b = device_assets(device)
    return b.manifest


MAX_SESSIONS = 24


def start(live: Live) -> dict[str, Any]:
    if len(SESSIONS) >= MAX_SESSIONS:
        raise HTTPException(429, "Too many sessions running; close one or wait a few minutes")
    live.task = asyncio.create_task(live.run())
    SESSIONS[live.id] = live
    return {"session_id": live.id, "device": live.device, "kind": live.kind, "stream": f"/v1/sessions/{live.id}/stream",
            "profile": live.profile.to_dict(), "fault_kinds": list(KINDS),
            "story": live.runner.story.to_dict() if live.runner else None}


@app.get("/v1/stories")
def stories() -> list[dict[str, Any]]:
    return [s.to_dict() for s in all_stories().values()]


@app.post("/v1/sessions")
async def create_session(body: CreateSession) -> dict[str, Any]:
    prof, bundle = device_assets(body.device)
    story = None
    if body.story:
        story = all_stories().get(body.story)
        if story is None or story.device != body.device:
            raise HTTPException(404, f"No story '{body.story}' for {body.device}")
    sid = uuid.uuid4().hex[:10]
    seed = story.seed if story else body.seed
    link = None
    if DEVICES[body.device]["spec"]["kind"] == "live":
        link = LINKS.get((body.link or "").upper())
        if link is None:
            raise HTTPException(404, "Pair a phone first: no such pairing code")
        for old_sid, old in list(SESSIONS.items()):   # one live session per phone: a new one replaces the old
            if old.link is link:
                SESSIONS.pop(old_sid, None)
                old.close()
                log.info("session %s replaced by a new session on link %s", old_sid, link.code)
    try:
        live = Live(sid, body.device, prof, bundle, body.speed, story=story, seed=seed, link=link)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    return start(live)


@app.get("/v1/sessions/{sid}/tape")
def tape(sid: str) -> dict[str, Any]:
    """Flight-recorder tape: everything needed to re-run this session exactly."""
    live = get_live(sid)
    with live.lock:
        try:
            t = live.session.tape()
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
    t["device"] = live.device
    return t


@app.post("/v1/replays")
async def create_replay(body: Tape, speed: float = 1.0) -> dict[str, Any]:
    t = body.model_dump(by_alias=True)
    device = str(t.get("device") or t["profile"].split("/")[0])
    prof, bundle = device_assets(device)
    try:
        rep = Replayer(t, prof, bundle)
    except (ValueError, KeyError, FileNotFoundError) as e:
        raise HTTPException(422, str(e)) from e
    sid = "r" + uuid.uuid4().hex[:9]
    return start(Live(sid, device, prof, bundle, max(0.25, min(8.0, speed)), replayer=rep))


@app.delete("/v1/sessions/{sid}")
def close_session(sid: str) -> dict[str, Any]:
    live = SESSIONS.pop(sid, None)
    if live is None:
        raise HTTPException(404, "No such session")
    live.close()
    return {"closed": sid}


@app.get("/v1/sessions/{sid}/snapshot")
def snapshot(sid: str) -> dict[str, Any]:
    live = get_live(sid)
    if live.error:
        raise HTTPException(409, f"Session failed: {live.error}")
    if live.latest is None:
        raise HTTPException(425, "Session warming up")
    return live.latest


@app.get("/v1/sessions/{sid}/history")
def history(sid: str) -> list[dict[str, Any]]:
    return get_live(sid).history


@app.post("/v1/sessions/{sid}/faults")
def inject(sid: str, body: FaultIn) -> dict[str, Any]:
    live = get_live(sid)
    if live.replayer is not None:
        raise HTTPException(409, "A replay follows its tape; faults cannot be added")
    if body.sensor not in live.profile.sensor_ids:
        raise HTTPException(422, f"Unknown sensor {body.sensor}")
    if body.kind not in KINDS:
        raise HTTPException(422, f"Unknown fault kind {body.kind}")
    with live.lock:
        return live.session.inject(body.sensor, body.kind, body.duration_s or math.inf, body.severity)


class ControlIn(BaseModel):
    yaw_rate: float = Field(ge=-120, le=120)
    seconds: float = Field(0.5, ge=0.05, le=5.0)


@app.post("/v1/sessions/{sid}/control")
def control(sid: str, body: ControlIn) -> dict[str, Any]:
    """Turn the wearer's head (glasses twin). Recorded on the flight-recorder tape."""
    live = get_live(sid)
    if live.replayer is not None:
        raise HTTPException(409, "A replay follows its tape")
    if not hasattr(live.session, "control"):
        raise HTTPException(422, "This device has no head to turn")
    with live.lock:
        try:
            return live.session.control(body.yaw_rate, body.seconds)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e


@app.delete("/v1/sessions/{sid}/faults")
def clear(sid: str, sensor: str | None = None) -> dict[str, Any]:
    live = get_live(sid)
    if live.replayer is not None:
        raise HTTPException(409, "A replay follows its tape; faults cannot be changed")
    with live.lock:
        return {"cleared": live.session.clear(sensor)}


@app.post("/v1/sessions/{sid}/pause")
def pause(sid: str, paused: bool = True) -> dict[str, Any]:
    live = get_live(sid)
    if not paused and live.runner is not None and live.runner.ready(live.session.t):
        raise HTTPException(409, "The story is waiting for its next chapter; use /story with action 'next'")
    live.paused = paused
    return {"paused": live.paused}


class StoryIn(BaseModel):
    action: Literal["next", "hold"]
    hold: bool = True


@app.post("/v1/sessions/{sid}/story")
def story_control(sid: str, body: StoryIn) -> dict[str, Any]:
    """Step through a story: go to the next chapter once it is ready, or switch between waiting and auto-advance."""
    live = get_live(sid)
    if live.runner is None:
        raise HTTPException(409, "This session is not playing a story")
    with live.lock:
        r, t = live.runner, live.session.t
        if body.action == "hold":
            r.hold = body.hold
            if not r.hold and live.paused and live.latest and (live.latest.get("story") or {}).get("ready"):
                live.paused = False      # switching to auto while waiting: carry on now
        elif (ch := r.next(t)) is not None:
            apply_chapter(live.session, ch)
            live.paused = False
        else:
            raise HTTPException(409, "The next chapter is not ready yet")
        return {"index": r.index, "hold": r.hold}


@app.get("/v1/sessions/{sid}/trace/{quantity}")
def trace(sid: str, quantity: str) -> dict[str, Any]:
    live = get_live(sid)
    if live.latest is None or quantity not in live.latest["traces"]:
        raise HTTPException(404, "No trace yet for that quantity")
    est = next(e for e in live.latest["estimates"] if e["quantity"] == quantity)
    owner = next(h for h in live.latest["health"] if h["sensor"] == est["owner"])
    return {"t": live.latest["t"], "estimate": est, "owner_health": owner, "trace": live.latest["traces"][quantity]}


@app.get("/v1/sessions/{sid}/audit")
def audit(sid: str) -> dict[str, Any]:
    eng = get_live(sid).session.engine
    return {"genesis": eng.audit.genesis, "head": eng.audit.head, "entries": eng.audit.entries}


@app.get("/v1/sessions/{sid}/audit/verify")
def verify(sid: str) -> dict[str, Any]:
    live = get_live(sid)
    eng = live.session.engine
    with live.lock:
        entries = list(eng.audit.entries)
    ok, bad = AuditLog.verify(entries, eng.audit.genesis)
    return {"ok": ok, "first_bad_index": bad, "entries": len(entries), "head": entries[-1]["hash"] if entries else eng.audit.genesis}


@app.get("/v1/sessions/{sid}/reports")
def reports(sid: str) -> list[dict[str, Any]]:
    return get_live(sid).session.engine.reports


# ---- ask the engine (local LLM via Ollama; read-only tools; answers checked by a provenance validator) ----
class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class GeminiKeyIn(BaseModel):
    key: str = Field(min_length=10, max_length=200)


ASK_LOCK = asyncio.Semaphore(1)          # one question at a time: the model shares this computer's GPU


@app.get("/v1/agent")
def agent_status() -> dict[str, Any]:
    from understudy import agent
    return agent.status()


@app.post("/v1/agent/gemini-key")
async def set_gemini_key(body: GeminiKeyIn) -> dict[str, Any]:
    """Use a Gemini API key until the server stops. Checked with Google first; kept in memory only, never on disk."""
    from understudy import agent
    why = await asyncio.to_thread(agent.check_gemini_key, body.key)
    if why:
        raise HTTPException(400, f"Google did not accept this key ({why}).")
    agent.set_gemini_key(body.key)
    log.info("Gemini key set for this server run")
    return await asyncio.to_thread(agent.status)


@app.delete("/v1/agent/gemini-key")
def forget_gemini_key() -> dict[str, Any]:
    from understudy import agent
    agent.set_gemini_key(None)
    return agent.status()


@app.post("/v1/sessions/{sid}/ask")
async def ask_engine(sid: str, body: AskIn) -> dict[str, Any]:
    import copy

    from understudy import agent
    live = get_live(sid)
    if live.latest is None:
        raise HTTPException(425, "Session warming up")
    st = await asyncio.to_thread(agent.status)
    if not st["available"]:
        hint = (f"Pull the local model (ollama pull {st['ollama_model']}) or add a free Gemini API key."
                if st["ollama"] else
                f"Add a free Gemini API key, or install Ollama (https://ollama.com) and run: ollama pull {st['ollama_model']}")
        raise HTTPException(503, f"No model available. {hint}")
    with live.lock:
        eng = live.session.engine
        snap = agent.Snapshot(tick=copy.deepcopy(live.latest), history=list(live.history),
                              events=clean([dict(e) for e in eng.events]), reports=clean(list(eng.reports)),
                              profile=live.profile.to_dict())
    async with ASK_LOCK:
        try:
            ans = await asyncio.to_thread(agent.ask, body.question, snap)
        except agent.ModelError as e:
            log.warning("ask on session %s: %s", sid, e)
            raise HTTPException(502, str(e)) from e
        except OSError as e:
            log.warning("ask on session %s: model did not answer: %s", sid, e)
            raise HTTPException(502, f"The {st['provider']} model did not answer: {e}") from e
    log.info("ask on session %s: %.1f s, check %s%s", sid, ans.seconds, "ok" if ans.check["ok"] else "failed",
             ", ran out of time" if ans.timed_out else "")
    return ans.to_dict()


@app.websocket("/v1/sessions/{sid}/stream")
async def stream(ws: WebSocket, sid: str) -> None:
    await ws.accept()
    live = SESSIONS.get(sid)
    if live is None:
        await ws.close(code=4404)
        return
    if live.error:
        await ws.send_json({"type": "error", "message": live.error})
        await ws.close(code=4500)
        return
    live.clients.add(ws)
    try:
        if live.latest:
            await ws.send_json(live.latest)
        while True:
            await ws.receive_text()      # keep-alive / ignore client messages
            live.last_seen = time.time()
    except WebSocketDisconnect:
        pass
    finally:
        live.clients.discard(ws)


# ---- live phones: pairing, ingest, calibration ----
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
MAX_LINKS = 8
INGEST: dict[str, WebSocket] = {}      # pairing code -> the phone socket currently streaming into it


def lan_addresses() -> list[str]:
    """This computer's IPv4 addresses on the local network (no network traffic is sent)."""
    out = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                out.add(ip)
    except OSError:
        pass
    return sorted(out)


def get_link(code: str) -> LiveLink:
    link = LINKS.get(code.upper())
    if link is None:
        raise HTTPException(404, "No such pairing code")
    return link


@app.post("/v1/live/links")
def create_link(request: Request) -> dict[str, Any]:
    """Pair a phone: returns a short code and the URLs the phone can open."""
    if len(LINKS) >= MAX_LINKS:
        oldest = min(LINKS.values(), key=lambda lk: lk.created)
        if oldest.connected:
            raise HTTPException(429, "Too many phones paired")
        LINKS.pop(oldest.code, None)
    code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(6))
    LINKS[code] = LiveLink(code)
    https_port = os.environ.get("UNDERSTUDY_HTTPS_PORT")
    hosted = public_url()
    if hosted:
        urls = [f"{hosted}/#/phone/{code}"]
    else:
        urls = [f"https://{ip}:{https_port}/#/phone/{code}" for ip in lan_addresses()] if https_port else []
    return {"code": code, "phone_path": f"/#/phone/{code}", "urls": urls, "https": bool(https_port or hosted),
            "hosted": bool(hosted),
            "usb_url": f"http://localhost:{http_port(request)}/#/phone/{code}", "http_port": http_port(request)}


def public_url() -> str:
    """The public https address when the server is hosted behind a TLS proxy (UNDERSTUDY_PUBLIC_URL, or the host a
    Hugging Face Space is served at); empty when it runs on this computer."""
    url = os.environ.get("UNDERSTUDY_PUBLIC_URL", "").strip().rstrip("/")
    if not url and os.environ.get("SPACE_HOST"):
        url = "https://" + os.environ["SPACE_HOST"].strip().rstrip("/")
    return url if url.startswith("https://") else ""


def http_port(request: Request) -> int:
    """The port this computer's console is served on (for the USB hint): the request's, unless it came in over https."""
    if request.url.scheme == "http" and request.url.port:
        return request.url.port
    return int(os.environ.get("PORT", "8000"))


@app.get("/v1/live/links/{code}")
def link_status(code: str) -> dict[str, Any]:
    return get_link(code).status()


@app.websocket("/v1/live/links/{code}/ingest")
async def ingest(ws: WebSocket, code: str) -> None:
    """The phone streams binary sensor packets here (format in understudy.ingest.live); it receives the engine's
    verdict about itself once a second."""
    link = LINKS.get(code.upper())
    await ws.accept()
    if link is None:
        await ws.close(code=4404)
        return
    # One phone per code, and the newest connection wins: a phone that lost Wi-Fi or locked its screen reconnects
    # before the server has noticed its old socket is dead, and must not be locked out by it. The replaced socket is
    # closed with 4410, which the phone treats as final (so two phones on one code do not keep taking turns).
    old = INGEST.get(link.code)
    if old is not None:
        log.info("link %s: a new connection replaces the old one", link.code)
        try:
            await asyncio.wait_for(old.close(code=4410), 1.0)
        except Exception:  # noqa: BLE001 - the old socket is already dead; nothing to tell it
            pass
    INGEST[link.code] = ws
    link.connected = True
    link.last_activity = time.time()
    log.info("link %s: phone connected", link.code)

    async def push_verdict() -> None:
        while True:
            await asyncio.sleep(1.0)
            await ws.send_json({"type": "status", **link.status()})

    pusher = asyncio.create_task(push_verdict())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                link.publish(msg["bytes"])
            elif msg.get("text"):
                try:
                    hello = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                if isinstance(hello, dict) and hello.get("type") == "hello":
                    link.client = {k: str(hello.get(k, ""))[:160] for k in ("ua", "motion", "camera", "mic")}
    except WebSocketDisconnect:
        pass
    finally:
        pusher.cancel()
        if INGEST.get(link.code) is ws:       # not when a newer connection has taken over
            INGEST.pop(link.code, None)
            link.connected = False
            link.last_activity = time.time()
            log.info("link %s: phone disconnected", link.code)


class CalibrateIn(BaseModel):
    seconds: float = Field(90.0, ge=45.0, le=240.0)
    device: str = "phone-live"


CALIB: dict[str, Any] = {"state": "idle"}


async def run_calibration(link: LiveLink, seconds: float, device: str) -> None:
    from understudy.onboard_live import IDENTITY, CalibrationError, onboard_phone
    src = LiveSource(link, IDENTITY, limit_s=seconds + 5, clock=time.monotonic)
    dt = 0.25
    t_start = time.perf_counter()
    try:
        n = int(seconds / dt)
        for i in range(n):
            src.step(dt)
            CALIB.update(progress=round((i + 1) / n, 3), elapsed=round(src.t, 1))
            await asyncio.sleep(max(0.0, t_start + (i + 1) * dt - time.perf_counter()))
        src.close()
        CALIB.update(state="fitting", message="Fitting the phone's axes, lens and models ..." if device == "phone-live"
                     else "Fitting the models on your recording ...")
        name = time.strftime("calib-%Y%m%d-%H%M%S")
        from understudy.ingest.live import recording_path
        src.rec.save(recording_path(name))
        fit_log: list[str] = []
        report = await asyncio.to_thread(onboard_phone, src.rec, Path(DEVICES[device]["bundle"]), 7, fit_log.append, device)
        CACHE.pop(device, None)
        CALIB.update(state="done", message="Calibrated.", report=report, log=fit_log, recording=name)
        log.info("calibration of %s done from recording %s", device, name)
    except CalibrationError as e:
        CALIB.update(state="failed", message=str(e))
        log.warning("calibration of %s rejected the recording: %s", device, e)
    except Exception as e:  # noqa: BLE001 - report, never crash the server
        CALIB.update(state="failed", message=f"Calibration failed: {type(e).__name__}: {e}")
        log.exception("calibration of %s failed", device)
    finally:
        src.close()


@app.post("/v1/live/links/{code}/calibrate")
async def calibrate(code: str, body: CalibrateIn) -> dict[str, Any]:
    link = get_link(code)
    if body.device not in DEVICES or DEVICES[body.device]["spec"]["kind"] != "live":
        raise HTTPException(422, "Only live devices are calibrated")
    if CALIB.get("state") in ("recording", "fitting"):
        raise HTTPException(409, "A calibration is already running")
    if not link.connected:
        raise HTTPException(409, "The phone is not streaming yet")
    CALIB.clear()
    CALIB.update(state="recording", code=link.code, device=body.device, seconds=body.seconds, progress=0.0, elapsed=0.0,
                 message="Recording. Hold the phone like a camera: still for a few seconds, then pan slowly."
                 if body.device == "phone-live" else "Recording. Talk for a while, listen for a while, step away once.")
    CALIB["task"] = asyncio.create_task(run_calibration(link, body.seconds, body.device))
    return {k: v for k, v in CALIB.items() if k != "task"}


@app.get("/v1/live/calibration")
def calibration_status(device: str = "phone-live") -> dict[str, Any]:
    if device not in DEVICES or DEVICES[device]["spec"]["kind"] != "live":
        raise HTTPException(404, "Unknown live device")
    out = {k: v for k, v in CALIB.items() if k != "task"}
    if out.get("device", device) != device:          # a calibration of the other device is running or done
        out = {"state": "idle"}
    f = Path(DEVICES[device]["bundle"]) / "calibration.json"
    if "report" not in out and f.exists():
        out["report"] = json.loads(f.read_text(encoding="utf-8"))
    return out


# ---- static web app (built React bundle) ----
DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("v1/"):        # an API typo gets a JSON 404, not the console's page
            raise HTTPException(404, f"No API route /{path}")
        f = DIST / path
        return FileResponse(f if f.is_file() else DIST / "index.html")
