from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.app import app

pytestmark = pytest.mark.skipif(not Path("artifacts/pump-motor-twin/bundle.pkl").exists(), reason="no bundle")


def test_session_stream_fault_and_audit():
    with TestClient(app) as c:
        assert c.get("/v1/healthz").json()["ok"]
        r = c.post("/v1/sessions", json={"device": "pump-motor-twin", "speed": 4}).json()
        sid = r["session_id"]
        with c.websocket_connect(f"/v1/sessions/{sid}/stream") as ws:
            tick = ws.receive_json()
            assert tick["schema"] == "understudy.tick/1"
            assert {e["provenance"] for e in tick["estimates"]} <= {"OBSERVED", "DEGRADED", "STALE", "AI_INFERRED"}
            f = c.post(f"/v1/sessions/{sid}/faults", json={"sensor": "tacho", "kind": "dropout"}).json()
            assert f["sensor"] == "tacho"
            saw_inferred = False
            for _ in range(40):
                tick = ws.receive_json()
                rpm = next(e for e in tick["estimates"] if e["quantity"] == "shaft.rpm")
                if rpm["provenance"] == "AI_INFERRED":
                    saw_inferred = True
                    break
            assert saw_inferred
        tr = c.get(f"/v1/sessions/{sid}/trace/shaft.rpm").json()
        assert tr["trace"]["path"] in ("inferred", "stale")
        v = c.get(f"/v1/sessions/{sid}/audit/verify").json()
        assert v["ok"] and v["entries"] >= 2
        assert c.post(f"/v1/sessions/{sid}/faults", json={"sensor": "nope", "kind": "dropout"}).status_code == 422

        # flight recorder: download the tape, replay it, get the same audit head
        c.post(f"/v1/sessions/{sid}/pause")
        tape = c.get(f"/v1/sessions/{sid}/tape").json()
        assert tape["schema"] == "understudy.tape/1" and tape["actions"][0]["sensor"] == "tacho"
        rep = c.post("/v1/replays?speed=8", json=tape).json()
        assert rep["kind"] == "replay"
        rid = rep["session_id"]
        with c.websocket_connect(f"/v1/sessions/{rid}/stream") as ws:
            while True:
                t = ws.receive_json()
                if t["replay"]["step"] >= tape["steps"]:
                    assert t["replay"]["matches"] is True
                    break
                assert t["replay"]["matches"] is None
        assert c.get(f"/v1/sessions/{rid}/audit/verify").json()["head"] == tape["audit_head"]
        assert c.post(f"/v1/sessions/{rid}/faults", json={"sensor": "tacho", "kind": "dropout"}).status_code == 409
        bad = dict(tape, bundle_sha256="0" * 64)
        assert c.post("/v1/replays", json=bad).status_code == 422
        assert c.delete(f"/v1/sessions/{rid}").json() == {"closed": rid}


def test_story_session_streams_narration():
    with TestClient(app) as c:
        ids = [s["id"] for s in c.get("/v1/stories").json()]
        assert "speed-without-tacho" in ids
        r = c.post("/v1/sessions", json={"story": "speed-without-tacho", "speed": 8}).json()
        assert r["kind"] == "story" and r["story"]["chapters"] >= 5
        with c.websocket_connect(f"/v1/sessions/{r['session_id']}/stream") as ws:
            t = ws.receive_json()
            assert t["story"]["chapter"]["title"] == "A healthy machine"
        assert c.post("/v1/sessions", json={"story": "nope"}).status_code == 404
