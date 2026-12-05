"""The demo can show what a broken sensor really measured, but that value must never reach the engine."""

from pathlib import Path

import pytest

from understudy.profiles import load_profile
from understudy.session import TwinSession
from understudy.train import Bundle

BUNDLE = Path("artifacts/pump-motor-twin")
pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.pkl").exists(), reason="no bundle")


def _run(shadow: bool = True):
    prof, b = load_profile("profiles/pump-motor-twin.yaml"), Bundle.load(BUNDLE)
    s = TwinSession(prof, b, seed=21, run_id="actual")
    if not shadow:  # a session that never keeps or computes the true readings
        s._shadow_push = lambda p: None
        s.actual = lambda: {}
    ticks = [s.step() for _ in range(20)]
    s.inject("tacho", "dropout")
    ticks += [s.step() for _ in range(40)]
    return s, ticks


def test_actual_only_while_a_fault_is_injected_and_never_changes_the_engine():
    s, ticks = _run()
    assert all("actual" not in t for t in ticks[:20])
    last = ticks[-1]
    assert set(last["actual"]) == {"shaft.rpm"}
    est = next(e for e in last["estimates"] if e["quantity"] == "shaft.rpm")
    assert est["provenance"] == "AI_INFERRED"
    assert abs(est["value"] - last["actual"]["shaft.rpm"]) / last["actual"]["shaft.rpm"] < 0.02
    # same seed, same fault: the engine's audit chain is identical with and without the true readings kept
    s2, _ = _run(shadow=False)
    assert s2.engine.audit.head == s.engine.audit.head
    s.clear()
    assert "actual" not in s.step()
