"""Live sensors from a phone (or any browser): wire format, pairing link, live source, packet recordings.

Wire format (one WebSocket binary message per packet, all little-endian):
    u32 header_len | header (UTF-8 JSON) | payload
    header: {"s": "imu"|"mic"|"cam", "t": phone time of the first sample/frame in ms (performance.now()),
             "rate": Hz (imu, mic), "n": samples, "w"/"h": frame size (cam)}
    payload: imu  float32 n x 6   [rotationRate alpha, beta, gamma (deg/s), accelIncludingGravity x, y, z (m/s^2)]
             mic  int16   n       mono PCM
             cam  uint8   h x w   grayscale
The phone resamples motion events onto a regular grid and timestamps audio by sample count, so both are regularly
sampled streams. Everything from the phone is untrusted: sizes, rates and values are checked before use.

Phone -> profile adapter: a phone reports rotation in its own axes, and which axis is "turning left/right" depends on
how it is held. Calibration (understudy.onboard_live) measures that once; `PhoneFrame` then maps every IMU packet to
the profile's body frame [yaw, pitch, roll, |accel| (g), 0, 0], so the feature plugins and fault injector stay
generic.

Recording: a LiveSource remembers which packets it delivered at which engine step. Saved as an .npz (no pickle), that
recording replays the session exactly, like a twin tape.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import Packet

LIVE_DIR = Path(__file__).resolve().parents[2] / "data" / "live"   # git-ignored
MAX_HEADER = 512
LIMITS = {"imu": 400, "mic": 16000, "cam": 1, "face": 50}   # max samples per packet
MAX_W, MAX_H = 320, 240
FACE_COLS = 4      # face tracker (browser): [face present 0/1, jaw open 0..1, face x -1..1, camera blocked 0/1]
FUTURE_TOLERANCE_S = 0.25        # how far ahead of the session clock a packet may land before the clock re-anchors
G = 9.81


class WireError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RawPacket:
    sensor: str          # "imu" | "mic" | "cam"
    t: float             # phone time, seconds
    rate: float
    data: np.ndarray


def decode(msg: bytes) -> RawPacket:
    """Parse and validate one phone message. Raises WireError on anything unexpected."""
    if len(msg) < 4:
        raise WireError("short message")
    (hl,) = struct.unpack_from("<I", msg, 0)
    if hl <= 0 or hl > MAX_HEADER or 4 + hl > len(msg):
        raise WireError("bad header length")
    try:
        h = json.loads(msg[4:4 + hl].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise WireError("bad header") from e
    if not isinstance(h, dict):
        raise WireError("bad header")
    s = h.get("s")
    if s not in LIMITS:
        raise WireError("unknown sensor")
    t = h.get("t")
    if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
        raise WireError("bad time")
    body = memoryview(msg)[4 + hl:]
    if s == "cam":
        w, hh = h.get("w"), h.get("h")
        if not (isinstance(w, int) and isinstance(hh, int) and 16 <= w <= MAX_W and 16 <= hh <= MAX_H):
            raise WireError("bad frame size")
        if len(body) != w * hh:
            raise WireError("frame size mismatch")
        return RawPacket("cam", t / 1000.0, 0.0, np.frombuffer(body, np.uint8).reshape(1, hh, w).copy())
    n, rate = h.get("n"), h.get("rate")
    if not (isinstance(n, int) and 1 <= n <= LIMITS[s]):
        raise WireError("bad sample count")
    ok_rate = {"imu": (20, 250), "face": (2, 60)}.get(s)
    if not (isinstance(rate, (int, float)) and (ok_rate[0] <= rate <= ok_rate[1] if ok_rate else rate in (8000, 16000))):
        raise WireError("bad rate")
    if s == "face":
        if len(body) != n * FACE_COLS * 4:
            raise WireError("face size mismatch")
        d = np.frombuffer(body, "<f4").reshape(n, FACE_COLS).astype(np.float32)
        if not np.all(np.isfinite(d)) or np.abs(d).max(initial=0) > 10:
            raise WireError("face values out of range")
        return RawPacket("face", t / 1000.0, float(rate), d)
    if s == "imu":
        if len(body) != n * 6 * 4:
            raise WireError("imu size mismatch")
        d = np.frombuffer(body, "<f4").reshape(n, 6).astype(np.float32)
        if not np.all(np.isfinite(d)) or np.abs(d).max(initial=0) > 1e4:
            raise WireError("imu values out of range")
        return RawPacket("imu", t / 1000.0, float(rate), d)
    if len(body) != n * 2:
        raise WireError("mic size mismatch")
    d = (np.frombuffer(body, "<i2").astype(np.float32) / 32768.0).reshape(n, 1)
    return RawPacket("mic", t / 1000.0, float(rate), d)


def encode(sensor: str, t_ms: float, data: np.ndarray, rate: float = 0.0) -> bytes:
    """The phone's side of the wire format (used by the fake phone and tests)."""
    if sensor == "cam":
        h = {"s": "cam", "t": t_ms, "w": int(data.shape[1]), "h": int(data.shape[0])}
        body = np.ascontiguousarray(data, np.uint8).tobytes()
    elif sensor in ("imu", "face"):
        h = {"s": sensor, "t": t_ms, "rate": rate, "n": int(len(data))}
        body = np.ascontiguousarray(data, "<f4").tobytes()
    else:
        h = {"s": "mic", "t": t_ms, "rate": rate, "n": int(len(data))}
        body = np.clip(np.asarray(data).reshape(-1) * 32768.0, -32768, 32767).astype("<i2").tobytes()
    hb = json.dumps(h).encode()
    return struct.pack("<I", len(hb)) + hb + body


def recording_path(name: str) -> Path:
    """Recordings are addressed by run id only (tapes come from users: no paths, no traversal)."""
    if not (1 <= len(name) <= 40 and all(c.isalnum() or c in "-_" for c in name)):
        raise ValueError("Bad recording name")
    return LIVE_DIR / f"{name}.npz"


# ---- phone axes -> body frame ------------------------------------------------------------------------------
@dataclass
class PhoneFrame:
    """Which phone gyro axis is yaw (turning left/right) and pitch, with signs. Found by calibration."""

    yaw_axis: int = 2
    yaw_sign: float = 1.0
    pitch_axis: int = 1
    pitch_sign: float = 1.0

    @staticmethod
    def from_config(cfg: dict[str, Any]) -> PhoneFrame:
        f = cfg.get("phone_frame") or {}
        return PhoneFrame(int(f.get("yaw_axis", 2)), float(f.get("yaw_sign", 1.0)),
                          int(f.get("pitch_axis", 1)), float(f.get("pitch_sign", 1.0)))

    def imu(self, raw: np.ndarray) -> np.ndarray:
        roll_axis = ({0, 1, 2} - {self.yaw_axis, self.pitch_axis}).pop() if self.yaw_axis != self.pitch_axis else 0
        acc = np.linalg.norm(raw[:, 3:6].astype(np.float64), axis=1) / G
        z = np.zeros(len(raw))
        return np.column_stack([raw[:, self.yaw_axis] * self.yaw_sign, raw[:, self.pitch_axis] * self.pitch_sign,
                                raw[:, roll_axis], acc, z, z]).astype(np.float32)


SENSOR_OF = {"imu": "imu", "mic": "mics", "cam": "cam", "face": "face"}     # wire name -> profile sensor id


# ---- pairing link ------------------------------------------------------------------------------------------
@dataclass
class LinkStats:
    packets: int = 0
    samples: int = 0
    last_wall: float = 0.0
    rejected: int = 0
    recent: deque[tuple[float, int]] = field(default_factory=deque)   # (arrival time, samples), last 5 s

    def add(self, now: float, n: int) -> None:
        self.packets += 1
        self.samples += n
        self.last_wall = now
        self.recent.append((now, n))
        while self.recent and self.recent[0][0] < now - 5.0:
            self.recent.popleft()

    def rate(self, now: float) -> float | None:
        """Samples per second over the last 5 s of arrivals."""
        r = [x for x in self.recent if x[0] >= now - 5.0]
        if len(r) < 3:
            return None
        span = r[-1][0] - r[0][0]
        return sum(n for _, n in r[1:]) / span if span > 0.2 else None


class LiveLink:
    """A paired phone. The ingest socket publishes into it; sessions and recorders subscribe."""

    def __init__(self, code: str) -> None:
        self.code = code
        self.created = time.time()
        self.lock = threading.Lock()
        self.subs: list[deque[RawPacket]] = []
        self.stats: dict[str, LinkStats] = {k: LinkStats() for k in LIMITS}
        self.connected = False
        self.client: dict[str, Any] = {}        # what the phone says about itself (user agent, motion support)
        self.frame_size: tuple[int, int] | None = None
        self.verdict: dict[str, Any] | None = None   # latest engine summary, shown on the phone
        self.last_error = ""
        self.rejected = 0                             # messages that failed validation
        self.dropped = 0                              # packets lost because a subscriber fell 4000 packets behind
        self.last_activity = time.time()

    def subscribe(self) -> deque[RawPacket]:
        q: deque[RawPacket] = deque(maxlen=4000)
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q: deque[RawPacket]) -> None:
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)

    def publish(self, msg: bytes) -> None:
        try:
            p = decode(msg)
        except WireError as e:
            self.rejected += 1
            self.last_error = str(e)
            return
        if p.sensor == "cam":
            size = p.data.shape[1:]
            if self.frame_size is None:
                self.frame_size = (int(size[0]), int(size[1]))
            elif size != self.frame_size:
                self.stats["cam"].rejected += 1
                self.last_error = "frame size changed"
                return
        self.last_activity = time.time()
        self.stats[p.sensor].add(self.last_activity, len(p.data))
        with self.lock:
            for q in self.subs:
                if q.maxlen is not None and len(q) >= q.maxlen:
                    self.dropped += 1                 # the deque would silently discard the oldest packet
                q.append(p)

    def status(self) -> dict[str, Any]:
        now = time.time()
        out = {}
        for k, st in self.stats.items():
            live = st.last_wall > 0 and now - st.last_wall < 1.5
            r = st.rate(now) if live else None
            out[SENSOR_OF[k]] = {"live": live, "packets": st.packets, "rejected": st.rejected,
                                 "rate": round(r, 1) if r is not None else None,
                                 "age_s": round(now - st.last_wall, 1) if st.last_wall else None}
        return {"code": self.code, "connected": self.connected, "sensors": out, "client": self.client,
                "frame": list(self.frame_size) if self.frame_size else None, "verdict": self.verdict,
                "subscribers": len(self.subs), "rejected": self.rejected, "dropped": self.dropped,
                "last_error": self.last_error}


# ---- live source -------------------------------------------------------------------------------------------
@dataclass
class Recording:
    """Packets in delivery order, tagged with the engine step that received them."""

    steps: list[int] = field(default_factory=list)
    packets: list[Packet] = field(default_factory=list)
    limit_s: float = 300.0
    full: bool = False
    step_t: list[float] = field(default_factory=list)   # session time of every step, so a replay uses the same clock

    def save(self, path: str | Path) -> str:
        arrays: dict[str, np.ndarray] = {}
        for sid in sorted({p.sensor for p in self.packets}):
            idx = [i for i, p in enumerate(self.packets) if p.sensor == sid]
            ps = [self.packets[i] for i in idx]
            arrays[f"{sid}/step"] = np.asarray([self.steps[i] for i in idx], np.int64)
            arrays[f"{sid}/t0"] = np.asarray([p.t0 for p in ps], np.float64)
            arrays[f"{sid}/rate"] = np.asarray([p.rate for p in ps], np.float64)
            arrays[f"{sid}/n"] = np.asarray([len(p.data) for p in ps], np.int64)
            arrays[f"{sid}/data"] = np.concatenate([p.data for p in ps]) if ps else np.zeros(0)
            if any(p.times is not None for p in ps):
                arrays[f"{sid}/times"] = np.concatenate([p.times for p in ps if p.times is not None])
        arrays["_order"] = np.asarray([[self.steps[i], i] for i in range(len(self.packets))], np.int64).reshape(-1, 2)
        arrays["_sensor_of"] = np.asarray([p.sensor for p in self.packets])
        arrays["_step_t"] = np.asarray(self.step_t, np.float64)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        raw = buf.getvalue()
        from ..atomic import write_bytes
        write_bytes(path, raw)
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def load(path: str | Path, sha256: str | None = None) -> Recording:
        raw = Path(path).read_bytes()
        if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Recording file does not match the tape (sha256)")
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        order = z["_sensor_of"]
        per: dict[str, list[Packet]] = {}
        for sid in sorted(set(order.tolist())):
            n, t0, rate, data = z[f"{sid}/n"], z[f"{sid}/t0"], z[f"{sid}/rate"], z[f"{sid}/data"]
            times = z[f"{sid}/times"] if f"{sid}/times" in z else None
            off, toff, ps = 0, 0, []
            for k in range(len(n)):
                d = data[off: off + n[k]]
                tt = None
                if times is not None:
                    tt = times[toff: toff + n[k]]
                    toff += int(n[k])
                ps.append(Packet(sid, float(t0[k]), float(rate[k]), d, tt))
                off += int(n[k])
            per[sid] = ps
        steps_of = {sid: z[f"{sid}/step"].tolist() for sid in per}
        rec = Recording()
        if "_step_t" in z:
            rec.step_t = z["_step_t"].tolist()
        cursor = dict.fromkeys(per, 0)
        for sid in order.tolist():
            i = cursor[sid]
            rec.packets.append(per[sid][i])
            rec.steps.append(int(steps_of[sid][i]))
            cursor[sid] = i + 1
        return rec


class LiveSource:
    """Turns the phone's packets into engine packets on the session clock.

    With a clock (the server passes time.monotonic), session time is real elapsed time, so it stays aligned with the
    phone's own timestamps even when a step runs late (a busy CPU). Without one (tests, offline tools), it advances by
    dt per step. Each step's time is recorded, so a replay reproduces the session exactly either way. The first packet
    fixes the offset between the phone's clock and session time; after that phone timestamps are used as they are, so
    jitter in network delivery does not distort the signals."""

    def __init__(self, link: LiveLink, frame: PhoneFrame, record: bool = True, limit_s: float = 300.0,
                 clock: Any = None) -> None:
        self.clock = clock
        self._t_start = clock() if clock is not None else 0.0
        self.link = link
        self.frame = frame
        self.q = link.subscribe()
        self.t = 0.0
        self.step_i = 0
        self.offset: float | None = None
        self.reanchors = 0
        self.record = record
        self.rec = Recording(limit_s=limit_s)

    def close(self) -> None:
        self.link.unsubscribe(self.q)

    def to_packet(self, r: RawPacket) -> Packet:
        dur = len(r.data) / r.rate if r.rate else 0.0
        if self.offset is None:
            self.offset = self.t - (r.t + dur) - 0.05
        elif r.t + dur + self.offset > self.t + FUTURE_TOLERANCE_S:
            # Data from the future cannot exist: the first packet was stale (it waited in a network or socket
            # backlog), so the clock offset is too large. Re-anchor on this packet. Never happens in steady state.
            self.offset = self.t - (r.t + dur) - 0.05
            self.reanchors += 1
        t0 = r.t + self.offset
        sid = SENSOR_OF[r.sensor]
        if r.sensor == "cam":
            return Packet(sid, t0, 0.0, r.data, np.asarray([t0]))
        data = self.frame.imu(r.data) if r.sensor == "imu" else r.data
        return Packet(sid, t0, r.rate, data)

    def step(self, dt: float) -> list[Packet]:
        if self.clock is not None:
            self.t = max(self.t + 1e-3, self.clock() - self._t_start)   # real elapsed time, strictly increasing
        else:
            self.t += dt
        out = []
        while self.q:
            out.append(self.to_packet(self.q.popleft()))
        if self.record and not self.rec.full:
            if self.t > self.rec.limit_s:
                self.rec.full = True
            else:
                self.rec.steps.extend([self.step_i] * len(out))
                self.rec.packets.extend(out)
                self.rec.step_t.append(self.t)
        self.step_i += 1
        return out


class PacketSource:
    """Replays a Recording: the same packets at the same engine steps."""

    def __init__(self, rec: Recording) -> None:
        self.t = 0.0
        self.step_i = 0
        self.step_t = rec.step_t
        self.by_step: dict[int, list[Packet]] = {}
        for s, p in zip(rec.steps, rec.packets, strict=True):
            self.by_step.setdefault(s, []).append(p)

    def step(self, dt: float) -> list[Packet]:
        # the recorded clock if there is one (live sessions), else the nominal step
        self.t = self.step_t[self.step_i] if self.step_i < len(self.step_t) else self.t + dt
        out = self.by_step.get(self.step_i, [])
        self.step_i += 1
        return out
