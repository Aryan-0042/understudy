"""Ask-the-engine: tools read a frozen snapshot; the validator catches invented numbers and inferred values stated as
measurements; the loop retries once with the validator's findings. A scripted model stands in for Ollama."""

from __future__ import annotations

from pathlib import Path

import pytest

from understudy.agent import Snapshot, Tools, ask, check_answer, collect_facts
from understudy.profiles import load_profile
from understudy.session import TwinSession
from understudy.train import Bundle

BUNDLE = Path("artifacts/pump-motor-twin")
pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.pkl").exists(), reason="no bundle")


@pytest.fixture(scope="module")
def snap() -> Snapshot:
    from server.app import clean
    prof, b = load_profile("profiles/pump-motor-twin.yaml"), Bundle.load(BUNDLE)
    s = TwinSession(prof, b, seed=5, run_id="agent")
    hist = []
    tick = None
    for i in range(60):
        if i == 8:
            s.inject("tacho", "dropout")
        tick = clean(s.step())
        hist.append({"t": tick["t"], "estimates": {e["quantity"]: [e["value"], *e["interval"], e["provenance"]]
                                                   for e in tick["estimates"]}})
    return Snapshot(tick, hist, clean(list(s.engine.events)), clean(list(s.engine.reports)), prof.to_dict())


def _rpm(snap: Snapshot) -> dict:
    return next(e for e in snap.tick["estimates"] if e["quantity"] == "shaft.rpm")


def test_tools_see_the_inferred_speed(snap):
    t = Tools(snap)
    r = {x["quantity"]: x for x in t.readings()["readings"]}
    assert r["shaft.rpm"]["provenance"] == "AI_INFERRED" and r["shaft.rpm"]["interval_90"][0] is not None
    assert any(h["sensor"] == "tacho" and h["state"] == "FAILED" for h in t.sensor_health()["sensors"])
    assert t.explain("shaft.rpm")["chosen"]["method"] in ("physics", "model")
    assert "error" in t.explain("no.such")
    assert "error" in t.call("inject_fault", {})                    # read-only: no such tool
    assert t.history("shaft.rpm", 10)["share_of_time_by_provenance"]


def test_validator_catches_inferred_value_stated_as_measured(snap):
    facts = collect_facts([("readings", Tools(snap).readings())])
    v = _rpm(snap)["value"]
    bad = check_answer(f"The shaft speed is {v:.1f} rpm, measured by the tachometer.", facts)
    assert not bad["ok"] and "provenance" in bad["numbers"][0]["issue"]
    bare = check_answer(f"The shaft speed is {v:.1f} rpm.", facts)
    assert not bare["ok"]
    lo, hi = _rpm(snap)["interval"]
    good = check_answer(f"The shaft speed is inferred at {v:.1f} rpm (90% interval {lo:.0f} to {hi:.0f}).", facts)
    assert good["ok"], good
    assert not check_answer("  ", facts)["ok"]                    # an empty answer is not a pass
    invented = check_answer("The bearing is at 8123.4 °C.", facts)
    assert not invented["ok"] and invented["numbers"][0]["issue"].startswith("unverified")


def test_loop_uses_tools_and_retries_on_a_violation(snap):
    v = _rpm(snap)["value"]
    lo, hi = _rpm(snap)["interval"]
    script = [
        {"content": "", "tool_calls": [{"function": {"name": "explain", "arguments": {"quantity": "shaft.rpm"}}}]},
        {"content": f"Speed is {v:.1f} rpm from the tachometer."},                         # violation
        {"content": f"The tachometer has failed, so speed is inferred: {v:.1f} rpm (90% interval {lo:.0f} to {hi:.0f})."},
    ]
    seen = []

    def fake(messages, tools):
        seen.append(len(tools))
        return script.pop(0)

    a = ask("Why is the speed orange?", snap, chat=fake)
    assert a.retried and a.check["ok"]
    assert a.calls[0]["tool"] == "explain"
    assert seen and all(n == 6 for n in seen)
