"""Regression tests for the failure modes found in the code review: bad profiles fail at load, bad tapes are rejected
before replay, a failing session is reported instead of freezing, a failed calibration leaves the saved files alone,
live time follows a real clock and replays exactly, the agent catches misattributed numbers and stops on time."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from understudy.atomic import write_text
from understudy.ingest.live import LiveLink, LiveSource, PacketSource, encode
from understudy.onboard_live import IDENTITY, CalibrationError, onboard_phone
from understudy.profiles import ProfileError, load_profile
from understudy.session import validate_tape

PUMP = "profiles/pump-motor-twin.yaml"


def _profile_with(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load(Path(PUMP).read_text(encoding="utf-8"))
    mutate(raw)
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def _rename_acc_de(r: dict) -> None:
    for s in r["sensors"]:
        if s["id"] == "acc_de":
            s["id"] = "motor_acc"
    for q in r["quantities"]:
        if q["owner"] == "acc_de":
            q["owner"] = "motor_acc"


@pytest.mark.parametrize("mutate, expect", [
    (lambda r: r["physics"][0].__setitem__("rule", "rpm_from_vibratoin"), "Unknown physics rule"),
    (lambda r: r["quantities"][0].__setitem__("feature", "rpmm"), "has no feature"),
    (_rename_acc_de, "does not provide"),
])
def test_profile_mistakes_fail_at_load(tmp_path, mutate, expect):
    with pytest.raises(ProfileError, match=expect):
        load_profile(_profile_with(tmp_path, mutate))


@pytest.mark.parametrize("action, expect", [
    ({"step": 1, "op": "inject", "sensor": "tacho", "kind": "bogus"}, "fault kind"),
    ({"step": 1, "op": "inject", "sensor": "nope", "kind": "dropout"}, "unknown sensor"),
    ({"step": 1, "op": "explode"}, "unknown op"),
    ({"step": 99, "op": "clear"}, "step"),
])
def test_bad_tapes_are_rejected_before_replay(action, expect):
    prof = load_profile(PUMP)
    tape = {"schema": "understudy.tape/1", "steps": 10, "actions": [action]}
    with pytest.raises(ValueError, match=expect):
        validate_tape(tape, prof)
    bad_state = {"schema": "understudy.tape/1", "steps": 10, "actions": [],
                 "source": {"kind": "twin", "machine": [{"duration": 5, "state": "ON_FIRE"}]}}
    with pytest.raises(ValueError, match="state"):
        validate_tape(bad_state, prof)
    validate_tape({"schema": "understudy.tape/1", "steps": 10, "actions": [{"step": 2, "op": "inject", "sensor": "tacho",
                   "kind": "dropout", "severity": 1.0, "duration_s": None}]}, prof)


def test_failing_session_is_reported_not_frozen():
    from fastapi.testclient import TestClient

    from server.app import SESSIONS, app
    if not Path("artifacts/pump-motor-twin/bundle.pkl").exists():
        pytest.skip("no bundle")
    with TestClient(app) as c:
        sid = c.post("/v1/sessions", json={"device": "pump-motor-twin", "speed": 8}).json()["session_id"]
        live = SESSIONS[sid]

        def boom():
            raise RuntimeError("simulated engine failure")
        live.session.step = boom
        for _ in range(50):
            if live.error:
                break
            time.sleep(0.05)
        assert live.error and "simulated engine failure" in live.error
        h = c.get("/v1/healthz").json()
        assert not h["ok"] and sid in h["failed_sessions"]
        assert c.get(f"/v1/sessions/{sid}/snapshot").status_code == 409
        with c.websocket_connect(f"/v1/sessions/{sid}/stream") as ws:
            assert ws.receive_json()["type"] == "error"
        c.delete(f"/v1/sessions/{sid}")


def test_replay_endpoint_rejects_a_bad_tape():
    from fastapi.testclient import TestClient

    from server.app import app
    if not Path("artifacts/pump-motor-twin/bundle.pkl").exists():
        pytest.skip("no bundle")
    tape = {"schema": "understudy.tape/1", "profile": "pump-motor-twin/1", "device": "pump-motor-twin", "seed": 1,
            "run_id": "x", "steps": 10, "actions": [{"step": 1, "op": "inject", "sensor": "tacho", "kind": "bogus"}]}
    with TestClient(app) as c:
        r = c.post("/v1/replays", json=tape)
        assert r.status_code == 422 and "fault kind" in r.text


def test_a_fault_the_tape_could_not_replay_is_refused_up_front():
    """A negative or NaN duration used to be accepted, and the saved tape then failed to load."""
    from fastapi.testclient import TestClient

    from server.app import app
    if not Path("artifacts/pump-motor-twin/bundle.pkl").exists():
        pytest.skip("no bundle")
    with TestClient(app) as c:
        sid = c.post("/v1/sessions", json={"device": "pump-motor-twin"}).json()["session_id"]
        for raw in ('{"sensor": "tacho", "kind": "stuck", "duration_s": -3}',
                    '{"sensor": "tacho", "kind": "stuck", "duration_s": NaN}',
                    '{"sensor": "tacho", "kind": "stuck", "duration_s": 0}'):
            r = c.post(f"/v1/sessions/{sid}/faults", content=raw, headers={"Content-Type": "application/json"})
            assert r.status_code == 422, raw
        assert c.post(f"/v1/sessions/{sid}/faults", json={"sensor": "tacho", "kind": "stuck", "duration_s": 3}).status_code == 200
        c.delete(f"/v1/sessions/{sid}")


def test_an_unknown_api_path_is_a_json_404_not_the_console_page():
    from fastapi.testclient import TestClient

    from server.app import app
    with TestClient(app) as c:
        r = c.get("/v1/no-such-route")
        assert r.status_code == 404 and r.headers["content-type"].startswith("application/json")


def test_failed_calibration_leaves_saved_files_untouched(tmp_path):
    out = tmp_path / "phone-live"
    out.mkdir()
    for name in ("profile.yaml", "bundle.pkl", "manifest.json", "calibration.json"):
        (out / name).write_text(f"previous {name}", encoding="utf-8")
    link = LiveLink("T")
    src = LiveSource(link, IDENTITY)
    for i in range(240):                          # 60 s of an IMU only: no camera, so calibration must refuse
        link.publish(encode("imu", 1000 + i * 250, np.zeros((25, 6), np.float32), rate=100.0))
        src.step(0.25)
    with pytest.raises(CalibrationError):
        onboard_phone(src.rec, out_dir=out, log=lambda *a: None)
    for name in ("profile.yaml", "bundle.pkl", "manifest.json", "calibration.json"):
        assert (out / name).read_text(encoding="utf-8") == f"previous {name}"
    assert not any(p.name.startswith(".phone-live") for p in tmp_path.iterdir())     # scratch folder cleaned up


def test_live_time_follows_the_clock_and_replays_exactly():
    now = [100.0]
    link = LiveLink("C")
    src = LiveSource(link, IDENTITY, clock=lambda: now[0])
    for dt_wall in (0.25, 0.25, 1.7, 0.25):       # the third step ran late (busy CPU)
        now[0] += dt_wall
        src.step(0.25)
    assert src.t == pytest.approx(2.45)            # real elapsed time, not 4 x 0.25
    rep = PacketSource(src.rec)
    times = [(rep.step(0.25), rep.t)[1] for _ in range(4)]
    assert times == pytest.approx(src.rec.step_t)


def test_link_counts_dropped_packets():
    link = LiveLink("D")
    link.subscribe()                               # a subscriber that never reads
    for i in range(4001):
        link.publish(encode("imu", 1000 + i, np.zeros((1, 6), np.float32), rate=100.0))
    assert link.status()["dropped"] == 1


def test_atomic_write_keeps_old_file_on_failure(tmp_path):
    p = tmp_path / "f.json"
    write_text(p, "old")

    class Boom(str):
        def encode(self, *a, **k):
            raise RuntimeError("disk full")
    with pytest.raises(RuntimeError):
        write_text(p, Boom("new"))
    assert p.read_text(encoding="utf-8") == "old" and len(list(tmp_path.iterdir())) == 1


def test_agent_catches_a_number_given_to_the_wrong_reading_and_stops_on_time():
    from understudy.agent import Fact, Snapshot, ask, check_answer
    facts = [Fact(1465.0, "readings/shaft.rpm/value", "shaft.rpm", "OBSERVED", "value", "Shaft speed"),
             Fact(62.5, "readings/sound.level/value", "sound.level", "OBSERVED", "value", "Sound level")]
    assert check_answer("The shaft speed is 1465 rpm.", facts)["ok"]
    bad = check_answer("The sound level is 1465 dB.", facts)
    assert not bad["ok"] and bad["numbers"][0]["issue"].startswith("attribution")
    snap = Snapshot({"t": 1.0, "health": [], "estimates": [], "traces": {}}, [], [], [],
                    {"profile": "x", "device": {}, "quantities": [], "sensors": []})
    a = ask("anything", snap, chat=lambda m, t: json.loads('{"content": "slow"}'), deadline_s=0.0)
    assert a.timed_out and not a.check["ok"]


def test_attribution_check_follows_the_reading_the_sentence_names():
    """Found by the agent evaluation (run 4): correct sentences flagged because a reading was named by its id in words
    ('speech activity') or another reading's label shared a word ('Partner in view')."""
    from understudy.agent import Fact, check_answer
    glasses = [Fact(0.5155, "readings/speech.activity/value", "speech.activity", "AI_INFERRED", "value", "Someone speaking"),
               Fact(59.169, "readings/sound.level/value", "sound.level", "AI_INFERRED", "value", "Sound level"),
               Fact(-13.24, "readings/head.turn_rate/value", "head.turn_rate", "OBSERVED", "value", "Head turn rate (gyro)"),
               Fact(-13.24, "readings/view.motion/value", "view.motion", "AI_INFERRED", "value", "View motion (camera)"),
               Fact(0.95, "readings/partner.visible/value", "partner.visible", "AI_INFERRED", "value", "Partner in view")]
    both = "AI inferred speech activity at 0.5155 and sound level at 59.169."
    assert check_answer(both, glasses)["ok"], check_answer(both, glasses)
    view = "The view motion is -13.24 °/s, inferred from the IMU's gyro data."
    assert check_answer(view, glasses)["ok"], check_answer(view, glasses)
    # still caught: a number moved to a reading the sentence names, that it does not belong to
    assert not check_answer("The sound level is 0.5155, inferred.", glasses)["ok"]


def test_peak_search_on_a_slope_at_the_band_edge_does_not_crash():
    """Spectrum values captured from a healthy pump-twin session that crashed after ~4.7 minutes: the band's largest bin
    is its last one, on a rising slope, so the parabolic fit blew up and log10(0) raised. It now stays within half a bin."""
    import math

    import numpy as np

    from understudy.features import _peak_interp
    freqs = np.arange(0, 200, 0.5)
    mag = np.full(len(freqs), 1e-6)
    mag[173:180] = [1.56943526e-05, 2.13802931e-05, 1.08235000e-05, 1.51734019e-05, 1.62383247e-05, 2.80048970e-05,
                    4.83033655e-05]
    f, amp, snr = _peak_interp(mag, freqs, 86.2679102725341, 89.2679102725341)
    assert abs(f - 89.0) <= 0.25 and amp > 0 and math.isfinite(snr)


def test_a_numeric_error_in_one_extractor_costs_that_sensor_not_the_session(monkeypatch):
    import understudy.features as F
    from understudy.session import session_from_spec
    if not Path("artifacts/pump-motor-twin/bundle.pkl").exists():
        pytest.skip("no bundle")
    from server.app import device_assets
    prof, bundle = device_assets("pump-motor-twin")
    s = session_from_spec({"kind": "twin"}, prof, bundle, 7, "feature-error")
    vib = [x.id for x in prof.sensors if x.modality == "vibration"][0]

    real = F.REGISTRY["vibration"]
    def flaky(w, cfg):
        if cfg is prof.sensor(vib).config:
            raise ValueError("math domain error")
        return real(w, cfg)
    monkeypatch.setitem(F.REGISTRY, "vibration", flaky)
    for _ in range(40):
        tick = s.step()                                 # must not raise
    errs = [e for e in s.engine.events if e["type"] == "feature_error"]
    assert len(errs) == 1 and errs[0]["sensor"] == vib  # logged once
    assert next(h for h in tick["health"] if h["sensor"] == vib)["state"] != "HEALTHY"
