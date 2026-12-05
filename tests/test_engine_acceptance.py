"""Acceptance tests on the pump twin (needs a trained bundle in artifacts/pump-motor-twin)."""

from pathlib import Path

import pytest

from understudy.profiles import ProfileError, load_profile
from understudy.session import TwinSession
from understudy.train import Bundle

ART = Path("artifacts/pump-motor-twin")
pytestmark = pytest.mark.skipif(not (ART / "bundle.pkl").exists(), reason="train the bundle first")


@pytest.fixture(scope="module")
def setup():
    return load_profile("profiles/pump-motor-twin.yaml"), Bundle.load(ART)


def run(session, seconds):
    ticks = []
    for _ in range(int(seconds * 4)):
        ticks.append(session.step())
    return ticks


def est(tick, q):
    return next(e for e in tick["estimates"] if e["quantity"] == q)


def health(tick, s):
    return next(h for h in tick["health"] if h["sensor"] == s)


def test_tacho_dropout_detected_inferred_by_physics_and_readmitted(setup):
    prof, b = setup
    s = TwinSession(prof, b, seed=3)
    run(s, 5)
    s.inject("tacho", "dropout")
    ticks = run(s, 10)
    first_fail = next(i for i, t in enumerate(ticks) if health(t, "tacho")["state"] == "FAILED")
    assert first_fail / 4 <= 1.0                                   # detected within 1 s
    last = ticks[-1]
    e = est(last, "shaft.rpm")
    assert e["provenance"] == "AI_INFERRED" and "tacho" not in e["inferred_from"]
    assert e["interval"][0] <= last["truth"]["rpm"] <= e["interval"][1]
    assert last["traces"]["shaft.rpm"]["chosen"]["method"] == "physics"
    s.clear("tacho")
    ticks = run(s, 5)
    assert health(ticks[-1], "tacho")["state"] == "HEALTHY"
    assert est(ticks[-1], "shaft.rpm")["provenance"] == "OBSERVED"


def test_silent_loose_mount_is_caught_and_never_shown_as_observed_after(setup):
    prof, b = setup
    s = TwinSession(prof, b, seed=4)
    run(s, 5)
    s.inject("acc_de", "loose_mount")
    ticks = run(s, 8)
    i = next(i for i, t in enumerate(ticks) if health(t, "acc_de")["state"] == "FAILED")
    assert i / 4 <= 5.0                                            # silent fault caught within 5 s
    assert all(est(t, "vib.vel_rms")["provenance"] != "OBSERVED" for t in ticks[i + 1:])


def test_no_false_alarms_on_clean_run(setup):
    prof, b = setup
    s = TwinSession(prof, b, seed=5)
    ticks = run(s, 60)
    fails = [(t["t"], h["sensor"]) for t in ticks for h in t["health"] if h["state"] == "FAILED"]
    assert fails == []
    assert ticks[-1]["provenance_violations"] == 0


def test_audit_chain_verifies(setup):
    prof, b = setup
    s = TwinSession(prof, b, seed=6)
    run(s, 3)
    s.inject("thermal", "occlusion")
    run(s, 4)
    s.clear("thermal")
    run(s, 4)
    ok, bad = s.engine.audit.verify(s.engine.audit.entries, s.engine.audit.genesis)
    assert ok and len(s.engine.audit.entries) >= 3


def test_yaml_boolean_state_names_are_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(Path("profiles/pump-motor-twin.yaml").read_text(encoding="utf-8").replace(
        '["OFF", "NORMAL"', '[OFF, "NORMAL"'), encoding="utf-8")
    with pytest.raises(ProfileError):
        load_profile(p)
