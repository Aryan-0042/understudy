"""Story narration must be true, and a recorded session must replay to the identical audit chain."""

from pathlib import Path

import pytest

from understudy.profiles import load_profile
from understudy.provenance import AuditLog
from understudy.session import TwinSession, replay
from understudy.story import StoryRunner, all_stories, apply_chapter, run_headless
from understudy.train import Bundle

BUNDLE = Path("artifacts/pump-motor-twin")
pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.pkl").exists(), reason="no bundle")


@pytest.fixture(scope="module")
def assets():
    return load_profile("profiles/pump-motor-twin.yaml"), Bundle.load(BUNDLE)


@pytest.mark.parametrize("story_id", sorted(all_stories()))
def test_story_claims_hold(story_id):
    story = all_stories()[story_id]
    bundle_dir = Path("artifacts") / story.device
    if not (bundle_dir / "bundle.pkl").exists():
        pytest.skip(f"no bundle for {story.device}")
    prof, b = load_profile(f"profiles/{story.device}.yaml"), Bundle.load(bundle_dir)
    r = run_headless(story, prof, b)
    assert r["failures"] == []


def test_story_waiting_for_next_plays_exactly_like_auto(assets):
    """Step-by-step mode stops the clock between chapters, so the engine sees exactly the auto-mode story."""
    prof, b = assets
    story = all_stories()["speed-without-tacho"]
    heads = []
    for hold in (False, True):
        s = TwinSession(prof, b, seed=story.seed, run_id="hold", machine=story.machine)
        r = StoryRunner(story, s.t, hold=hold)
        waits = 0
        while s.t - r.t0 < story.duration:
            for ch in r.advance(s.t):
                apply_chapter(s, ch)
            if r.ready(s.t):          # the viewer reads for as long as they like; time does not move
                waits += 1
                apply_chapter(s, r.next(s.t))
            s.step()
        assert waits == (len(story.chapters) - 1 if hold else 0)
        heads.append(s.engine.audit.head)
    assert heads[0] == heads[1]


def test_replay_reproduces_audit_chain(assets):
    prof, b = assets
    s = TwinSession(prof, b, seed=321, run_id="rec")
    original = []
    for i in range(60):
        if i == 10:
            s.inject("tacho", "dropout")
        if i == 20:
            s.inject("acc_de", "loose_mount")
        if i == 40:
            s.clear()
        original.append(s.step())
    tape = s.tape()
    assert tape["steps"] == 60 and len(tape["actions"]) == 3

    replayed = list(replay(tape, prof, b))
    assert len(replayed) == 60
    for a, r in zip(original, replayed, strict=True):
        assert a["t"] == r["t"]
        assert [(e["quantity"], e["value"], e["provenance"]) for e in a["estimates"]] == \
               [(e["quantity"], e["value"], e["provenance"]) for e in r["estimates"]]
    rs = replay.last.session
    assert rs.engine.audit.head == tape["audit_head"]
    assert AuditLog.verify(rs.engine.audit.entries, rs.engine.audit.genesis)[0]


def test_replay_rejects_other_bundle(assets):
    prof, b = assets
    tape = TwinSession(prof, b, seed=1, run_id="x").tape()
    tape["bundle_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        next(replay(tape, prof, b))
