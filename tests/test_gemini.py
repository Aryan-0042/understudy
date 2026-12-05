"""Ask the engine through Google Gemini: message conversion, thought signatures sent back unchanged, tool results
matched to their calls, token accounting, falling back to the next free model on a rate limit, backend choice, and the
key endpoint. A fake Google endpoint stands in for the real one (no key or network needed)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from understudy import agent

BUNDLE = Path("artifacts/pump-motor-twin")
pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.pkl").exists(), reason="no bundle")


@pytest.fixture(scope="module")
def snap() -> agent.Snapshot:
    from server.app import clean
    from understudy.profiles import load_profile
    from understudy.session import TwinSession
    from understudy.train import Bundle
    prof = load_profile("profiles/pump-motor-twin.yaml")
    s = TwinSession(prof, Bundle.load(BUNDLE), seed=5, run_id="gemini")
    tick = None
    for i in range(40):
        if i == 8:
            s.inject("tacho", "dropout")
        tick = clean(s.step())
    return agent.Snapshot(tick, [], clean(list(s.engine.events)), clean(list(s.engine.reports)), prof.to_dict())


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(agent, "PROVIDER", "auto")
    monkeypatch.setattr(agent, "_ollama_models", lambda: None)        # no local model on this "computer"
    agent.set_gemini_key("test-key-0123456789")
    yield
    agent.set_gemini_key(None)


def _http(code: int, msg: str = "x") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example", code, msg, {}, io.BytesIO(json.dumps({"error": {"message": msg}}).encode()))


def _rpm(snap) -> dict:
    return next(e for e in snap.tick["estimates"] if e["quantity"] == "shaft.rpm")


def test_request_conversion_keeps_signatures_and_pairs_tool_results():
    msgs = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "explain", "arguments": {"quantity": "shaft.rpm"}}, "id": "c1"},
                {"function": {"name": "readings", "arguments": {}}, "id": "c2"}],
             "_raw": {"role": "model", "parts": [{"functionCall": {"name": "explain", "args": {"quantity": "shaft.rpm"}, "id": "c1"},
                                                  "thoughtSignature": "SIG"},
                                                 {"functionCall": {"name": "readings", "args": {}, "id": "c2"}}]}},
            {"role": "tool", "tool_name": "explain", "content": json.dumps({"value": 1464})}]
    tools = [{"type": "function", "function": {"name": "readings", "description": "d", "parameters": {"type": "object", "properties": {}, "required": []}}},
             {"type": "function", "function": {"name": "explain", "description": "d", "parameters": {"type": "object", "properties": {"quantity": {"type": "string"}}, "required": ["quantity"]}}}]
    body = agent.gemini_request(msgs, tools)
    assert body["systemInstruction"]["parts"][0]["text"] == "rules"
    roles = [c["role"] for c in body["contents"]]
    assert roles == ["user", "model", "user"]
    assert body["contents"][1]["parts"][0]["thoughtSignature"] == "SIG"          # sent back exactly as received
    responses = [p["functionResponse"] for p in body["contents"][2]["parts"]]
    assert responses[0] == {"name": "explain", "response": {"value": 1464}, "id": "c1"}
    assert responses[1]["id"] == "c2" and responses[1]["response"] == {"error": "not run"}   # every call is answered
    decl = {d["name"]: d for d in body["tools"][0]["functionDeclarations"]}
    assert "parameters" not in decl["readings"] and decl["explain"]["parameters"]["required"] == ["quantity"]


def test_response_conversion_hides_thoughts_and_counts_tokens():
    d = {"candidates": [{"content": {"role": "model", "parts": [{"text": "scratch work", "thought": True},
                                                               {"text": "The speed is inferred."}]}}],
         "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 40, "thoughtsTokenCount": 300}}
    m = agent.gemini_message(d, "gemini-x", 1.5)
    assert m["content"] == "The speed is inferred." and "tool_calls" not in m
    assert m["_usage"]["prompt_tokens"] == 1200 and m["_usage"]["output_tokens"] == 340
    with pytest.raises(agent.ModelError):
        agent.gemini_message({"promptFeedback": {"blockReason": "SAFETY"}}, "gemini-x", 0.1)


def test_ask_through_gemini_end_to_end(snap, key, monkeypatch):
    rpm = _rpm(snap)
    v, lo, hi = rpm["value"], *rpm["interval"]
    sent: list[dict] = []

    def fake_post(path, body, k, timeout):
        assert k == "test-key-0123456789" and path.startswith("models/gemini-")
        sent.append(json.loads(json.dumps(body)))
        if len(sent) == 1:
            return {"candidates": [{"content": {"role": "model", "parts": [
                {"functionCall": {"name": "explain", "args": {"quantity": "shaft.rpm"}, "id": "a1"}, "thoughtSignature": "S1"}]}}],
                "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 10, "thoughtsTokenCount": 50}}
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"text": f"Shaft speed is inferred at {v:.1f} rpm (90% interval {lo:.1f} to {hi:.1f} rpm)."}]}}],
            "usageMetadata": {"promptTokenCount": 1500, "candidatesTokenCount": 30, "thoughtsTokenCount": 0}}
    monkeypatch.setattr(agent, "_gemini_post", fake_post)

    a = agent.ask("What is the shaft speed?", snap)
    assert a.provider == "gemini" and a.model == agent.GEMINI_MODELS[0] and not a.to_dict()["local"]
    assert a.check["ok"], a.check
    assert [c["tool"] for c in a.calls] == ["explain"]
    model_turn = sent[1]["contents"][-2]
    assert model_turn["role"] == "model" and model_turn["parts"][0]["thoughtSignature"] == "S1"
    assert sent[1]["contents"][-1]["parts"][0]["functionResponse"]["id"] == "a1"
    assert a.usage["model_calls"] == 2 and a.usage["prompt_tokens"] == 2500 and a.usage["output_tokens"] == 90


def test_rate_limit_falls_back_to_the_next_free_model(snap, key, monkeypatch):
    rpm = _rpm(snap)
    tried = []

    def fake_post(path, body, k, timeout):
        tried.append(path)
        if agent.GEMINI_MODELS[0] in path:
            raise _http(429, "quota")
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"text": f"Shaft speed is inferred at {rpm['value']:.1f} rpm (90% interval {rpm['interval'][0]:.1f} to "
                     f"{rpm['interval'][1]:.1f} rpm)."}]}}]}
    monkeypatch.setattr(agent, "_gemini_post", fake_post)
    a = agent.ask("What is the shaft speed?", snap)
    assert a.model == agent.GEMINI_MODELS[1] and a.check["ok"]

    monkeypatch.setattr(agent, "_gemini_post", lambda *a, **k: (_ for _ in ()).throw(_http(429, "quota")))
    with pytest.raises(agent.ModelError, match="free-tier limit"):
        agent.ask("What is the shaft speed?", snap)

    monkeypatch.setattr(agent, "_gemini_post", lambda *a, **k: (_ for _ in ()).throw(_http(403, "API key not valid")))
    with pytest.raises(agent.ModelError, match="Check the API key"):
        agent.ask("What is the shaft speed?", snap)


def test_backend_choice(monkeypatch):
    monkeypatch.setattr(agent, "PROVIDER", "auto")
    agent.set_gemini_key(None)
    monkeypatch.setattr(agent, "_ollama_models", lambda: None)
    assert agent.status()["available"] is False
    agent.set_gemini_key("k" * 20)
    try:
        assert agent.status()["provider"] == "gemini"
        monkeypatch.setattr(agent, "_ollama_models", lambda: [agent.MODEL])     # a local model wins when present
        st = agent.status()
        assert st["provider"] == "ollama" and st["local"]
        monkeypatch.setattr(agent, "PROVIDER", "gemini")                         # unless Gemini is asked for
        assert agent.status()["provider"] == "gemini"
    finally:
        agent.set_gemini_key(None)


def test_key_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from server.app import app
    monkeypatch.setattr(agent, "PROVIDER", "auto")
    monkeypatch.setattr(agent, "_ollama_models", lambda: None)
    monkeypatch.setattr(agent, "check_gemini_key", lambda k: None if k == "good-key-0123" else "HTTP 400: API key not valid")
    with TestClient(app) as c:
        assert c.post("/v1/agent/gemini-key", json={"key": "bad-key-01234"}).status_code == 400
        r = c.post("/v1/agent/gemini-key", json={"key": "good-key-0123"})
        assert r.status_code == 200 and r.json()["provider"] == "gemini"
        assert c.delete("/v1/agent/gemini-key").json()["available"] is False
    agent.set_gemini_key(None)


def test_answers_are_plain_text():
    latex = "Failed at $t = 6.5" + chr(92) + "text{ s}$ (90" + chr(92) + "% interval)."     # chr(92) is a backslash
    assert agent.strip_think(latex) == "Failed at t = 6.5 s (90% interval)."
    assert agent.strip_think("<think>scratch 1465</think>Speed is inferred.") == "Speed is inferred."
