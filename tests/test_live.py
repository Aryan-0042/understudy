"""Live phone path: wire format checks, recording round trip, calibration recovers a hidden phone setup, live
session behaviour under a covered lens, exact replay, and the pairing/ingest API."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

import understudy.ingest.live as live_mod
from understudy.ingest.live import LiveLink, LiveSource, PhoneFrame, Recording, WireError, decode, encode
from understudy.onboard_live import IDENTITY, CalibrationError, onboard_phone
from understudy.profiles import load_profile
from understudy.session import LiveSession, replay
from understudy.sim.phone_feed import twin_messages
from understudy.train import Bundle


def _msg(header: dict, body: bytes) -> bytes:
    hb = json.dumps(header).encode()
    return struct.pack("<I", len(hb)) + hb + body


@pytest.mark.parametrize("msg", [
    b"",
    b"\x00\x00",
    struct.pack("<I", 9999) + b"{}",
    _msg({"s": "gps", "t": 1}, b""),
    _msg({"s": "imu", "t": 1, "rate": 100, "n": 2}, b"\x00" * 10),                          # size mismatch
    _msg({"s": "imu", "t": 1, "rate": 5000, "n": 1}, np.zeros(6, "<f4").tobytes()),         # rate out of range
    _msg({"s": "imu", "t": 1, "rate": 100, "n": 1}, np.full(6, np.nan, "<f4").tobytes()),   # NaN
    _msg({"s": "mic", "t": 1, "rate": 44100, "n": 4}, b"\x00" * 8),
    _msg({"s": "cam", "t": 1, "w": 4000, "h": 10}, b""),
    _msg({"s": "cam", "t": -5, "w": 16, "h": 16}, b"\x00" * 256),
])
def test_decode_rejects_bad_input(msg):
    with pytest.raises(WireError):
        decode(msg)


def test_encode_decode_round_trip():
    imu = np.arange(60, dtype=np.float32).reshape(10, 6)
    p = decode(encode("imu", 1500.0, imu, rate=100.0))
    assert p.sensor == "imu" and p.t == 1.5 and p.rate == 100.0 and np.array_equal(p.data, imu)
    fr = (np.arange(160 * 120) % 251).astype(np.uint8).reshape(120, 160)
    assert np.array_equal(decode(encode("cam", 0.0, fr)).data[0], fr)
    mic = np.linspace(-0.5, 0.5, 1600)
    assert np.allclose(decode(encode("mic", 0.0, mic, rate=16000.0)).data[:, 0], mic, atol=1 / 32768)


def test_phone_frame_maps_axes():
    raw = np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 9.81]], np.float32)
    body = PhoneFrame(yaw_axis=2, yaw_sign=-1.0, pitch_axis=0, pitch_sign=1.0).imu(raw)
    assert body[0, 0] == -3.0 and body[0, 1] == 1.0 and body[0, 2] == 2.0 and abs(body[0, 3] - 1.0) < 1e-6


def _record(seconds: float, frame: PhoneFrame, **kw) -> Recording:
    link = LiveLink("T")
    src = LiveSource(link, frame)
    for _, msgs in twin_messages(seconds, **kw):
        for m in msgs:
            link.publish(m)
        src.step(0.25)
    return src.rec


def test_recording_round_trip(tmp_path):
    rec = _record(6, IDENTITY)
    rec.save(tmp_path / "r.npz")
    back = Recording.load(tmp_path / "r.npz")
    assert back.steps == rec.steps and len(back.packets) == len(rec.packets)
    for a, b in zip(rec.packets, back.packets, strict=True):
        assert a.sensor == b.sensor and a.t0 == b.t0 and a.rate == b.rate and np.array_equal(a.data, b.data)
    with pytest.raises(ValueError):
        Recording.load(tmp_path / "r.npz", sha256="0" * 64)
    with pytest.raises(ValueError):
        live_mod.recording_path("../../etc/passwd")


def test_calibration_rejects_a_still_phone(tmp_path):
    rec = _record(50, IDENTITY, covered_from=0.0)          # lens covered the whole time: no optical flow
    with pytest.raises(CalibrationError):
        onboard_phone(rec, out_dir=tmp_path, log=lambda *a: None)


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    out = tmp_path_factory.mktemp("phone")
    rec = _record(90, IDENTITY)                           # fake phone: yaw on axis 2, sign -1, pitch on axis 0
    report = onboard_phone(rec, out_dir=out, log=lambda *a: None)
    return out, report


def test_calibration_recovers_hidden_axes_and_lens(calibrated):
    _, rep = calibrated
    ax = rep["axes"]
    assert (ax["yaw_axis"], ax["yaw_sign"], ax["pitch_axis"]) == (2, -1.0, 0)
    assert abs(ax["correlation"][2]) > 0.95
    assert abs(ax["hfov_deg"] - 90.0) < 8.0                # the twin's true HFOV, from data alone (assumed 65°)
    assert "device.turn_rate" in rep["checks"]["imu"] and "view.motion" in rep["checks"]["cam"]


def test_live_session_covered_lens_then_exact_replay(calibrated, tmp_path, monkeypatch):
    out, _ = calibrated
    monkeypatch.setattr(live_mod, "LIVE_DIR", tmp_path)
    prof, bundle = load_profile(out / "profile.yaml"), Bundle.load(out)
    link = LiveLink("LIVE01")
    s = LiveSession(prof, bundle, link, seed=4, run_id="livetest")
    ticks = []
    for _, msgs in twin_messages(40, seed=11, covered_from=25.0):
        for m in msgs:
            link.publish(m)
        ticks.append(s.step())
    by_t = {round(t["t"], 2): t for t in ticks}
    early = by_t[20.0]
    assert {h["sensor"]: h["state"] for h in early["health"]}["cam"] == "HEALTHY"
    late = ticks[-1]
    cam = next(h for h in late["health"] if h["sensor"] == "cam")
    assert cam["state"] == "FAILED" and cam["reason"] == "BLOCKED"
    vm = next(e for e in late["estimates"] if e["quantity"] == "view.motion")
    assert vm["provenance"] == "AI_INFERRED" and vm["method"] == "physics:optical_flow_from_gyro"
    assert late["mode"] == "LIVE"

    tape = s.tape()
    assert tape["source"]["kind"] == "packets"
    s.close()
    replayed = list(replay(tape, prof, bundle))
    assert len(replayed) == len(ticks)
    assert replay.last.session.engine.audit.head == tape["audit_head"]


def test_pairing_and_ingest_api():
    from fastapi.testclient import TestClient

    from server.app import app
    with TestClient(app) as c:
        code = c.post("/v1/live/links").json()["code"]
        assert len(code) == 6
        with c.websocket_connect(f"/v1/live/links/{code}/ingest") as ws:
            ws.send_text(json.dumps({"type": "hello", "ua": "test", "motion": "yes"}))
            n = 0
            for _, msgs in twin_messages(2):
                for m in msgs:
                    ws.send_bytes(m)
                    n += 1
            ws.send_bytes(b"garbage")
            st = c.get(f"/v1/live/links/{code}").json()
            for _ in range(50):                  # the socket handler runs concurrently; wait until it caught up
                if sum(v["packets"] for v in st["sensors"].values()) >= n:
                    break
                st = c.get(f"/v1/live/links/{code}").json()
            assert st["connected"] and st["client"]["ua"] == "test"
            assert st["sensors"]["imu"]["packets"] > 0 and st["sensors"]["cam"]["packets"] > 0
        assert c.get("/v1/live/links/NOPE00").status_code == 404
        assert c.post("/v1/sessions", json={"device": "phone-live", "link": "NOPE00"}).status_code in (404, 503)


def test_a_reconnecting_phone_takes_over_its_code():
    """A phone that drops off Wi-Fi reconnects before the server notices its old socket is dead: the new connection
    must win (the old one is closed with 4410), not be refused, and the link must stay connected."""
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from server.app import app
    with TestClient(app) as c:
        code = c.post("/v1/live/links").json()["code"]
        with c.websocket_connect(f"/v1/live/links/{code}/ingest") as old:
            old.send_text(json.dumps({"type": "hello", "ua": "first"}))
            with c.websocket_connect(f"/v1/live/links/{code}/ingest") as new:
                new.send_text(json.dumps({"type": "hello", "ua": "second"}))
                with pytest.raises(WebSocketDisconnect) as e:
                    for _ in range(5):
                        old.receive_json()
                assert e.value.code == 4410
                st = c.get(f"/v1/live/links/{code}").json()
                for _ in range(50):
                    if st["client"].get("ua") == "second":
                        break
                    st = c.get(f"/v1/live/links/{code}").json()
                assert st["connected"] and st["client"]["ua"] == "second"
            # the newest connection closing ends the link's connection
            for _ in range(50):
                st = c.get(f"/v1/live/links/{code}").json()
                if not st["connected"]:
                    break
            assert not st["connected"]


def test_pairing_hint_uses_the_real_port():
    from fastapi.testclient import TestClient

    from server.app import app
    with TestClient(app, base_url="http://127.0.0.1:8123") as c:
        link = c.post("/v1/live/links").json()
        assert link["usb_url"].startswith("http://localhost:8123/") and link["http_port"] == 8123


def test_stale_first_packet_reanchors_the_clock():
    """A packet that waited in a backlog must not push later, fresh data into the future."""
    link = LiveLink("T2")
    src = LiveSource(link, IDENTITY)
    imu = np.zeros((25, 6), np.float32)
    link.publish(encode("imu", 1000.0, imu, rate=100.0))       # stale: phone time 1.0 s
    src.step(0.25)
    link.publish(encode("imu", 6000.0, imu, rate=100.0))       # fresh: 5 s later on the phone clock
    out = src.step(0.25)
    assert src.reanchors == 1
    assert out[0].t_end <= src.t + 0.25


def test_ood_guard_skips_learned_checks_outside_calibration(calibrated):
    """A learned cross-check is silent when its inputs leave the calibrated range; the owner's own reading is not
    excused, and physics checks are not affected."""
    from understudy.engine import Engine
    out, _ = calibrated
    prof, bundle = load_profile(out / "profile.yaml"), Bundle.load(out)
    assert prof.engine.get("ood_guard") and bundle.envelope
    eng = Engine(prof, bundle, run_id="ood")
    eng._ood = {}
    qm = bundle.quantities["view.shake"]                     # learned from the other sensors (imu, mics)
    feats = {c: (lo + hi) / 2 for c, (lo, hi) in bundle.envelope.items()}
    usable = set(prof.sensor_ids)
    assert not eng._outside_calibration(qm, feats, usable, "view.shake", True)
    feats["cam.bob"] = 1e6                                    # the owner's own reading: never excused
    assert not eng._outside_calibration(qm, feats, usable, "view.shake", True)
    feats["imu.bob"] = 1e6                                    # an input far outside calibration
    assert eng._outside_calibration(qm, feats, usable, "view.shake", True)
    assert eng._ood["view.shake"] == ["imu.bob"]


@pytest.fixture(scope="module")
def webcam(tmp_path_factory):
    out = tmp_path_factory.mktemp("webcam")
    link = LiveLink("WC")
    src = LiveSource(link, PhoneFrame())
    for _, msgs in twin_messages(90, webcam=True):
        for m in msgs:
            link.publish(m)
        src.step(0.25)
    return out, onboard_phone(src.rec, out_dir=out, log=lambda *a: None, device="webcam-live")


def test_webcam_muted_mic_speech_inferred_from_lips(webcam):
    """The glasses story with a face tracker: mute the mic while talking; speech comes from lip motion, labelled."""
    out, rep = webcam
    assert rep["axes"] is None and "speech.activity" in rep["checks"]["mics"]
    prof, bundle = load_profile(out / "profile.yaml"), Bundle.load(out)
    link = LiveLink("WC2")
    s = LiveSession(prof, bundle, link, seed=3, run_id="webcam")
    ticks = []
    for _, msgs in twin_messages(45, seed=11, webcam=True, muted_from=25.0, conversation=True):
        for m in msgs:
            link.publish(m)
        ticks.append(s.step())
    before = [next(e for e in t["estimates"] if e["quantity"] == "speech.activity") for t in ticks if 10 < t["t"] < 24]
    assert all(e["provenance"] == "OBSERVED" for e in before)
    late = ticks[-1]
    mics = next(h for h in late["health"] if h["sensor"] == "mics")
    sp = next(e for e in late["estimates"] if e["quantity"] == "speech.activity")
    assert mics["state"] == "FAILED" and mics["reason"] == "STUCK"
    assert sp["provenance"] == "AI_INFERRED" and "face" in sp["inferred_from"]


@pytest.mark.parametrize("env, expect", [
    ({}, ""),
    ({"SPACE_HOST": "someone-understudy.hf.space"}, "https://someone-understudy.hf.space"),
    ({"UNDERSTUDY_PUBLIC_URL": "https://demo.example.org/", "SPACE_HOST": "x.hf.space"}, "https://demo.example.org"),
    ({"UNDERSTUDY_PUBLIC_URL": "http://insecure.example.org"}, ""),
])
def test_hosted_pairing_link_uses_the_public_https_address(env, expect, monkeypatch):
    """Behind a TLS proxy (a Hugging Face Space) the phone link is the public https address, not a LAN one."""
    from fastapi.testclient import TestClient

    from server.app import app
    for k in ("SPACE_HOST", "UNDERSTUDY_PUBLIC_URL", "UNDERSTUDY_HTTPS_PORT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with TestClient(app) as c:
        r = c.post("/v1/live/links").json()
    assert r["hosted"] is bool(expect)
    assert r["urls"] == ([f"{expect}/#/phone/{r['code']}"] if expect else [])
