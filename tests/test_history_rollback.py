"""After a silent fault is confirmed, 'last good value' must not include the readings taken while it went undetected."""

from pathlib import Path

import pytest

from understudy.profiles import load_profile
from understudy.session import TwinSession
from understudy.train import Bundle

BUNDLE = Path("artifacts/pump-motor-twin")
pytestmark = pytest.mark.skipif(not (BUNDLE / "bundle.pkl").exists(), reason="no bundle")


def test_last_value_rolls_back_to_before_the_silent_fault():
    prof, b = load_profile("profiles/pump-motor-twin.yaml"), Bundle.load(BUNDLE)
    s = TwinSession(prof, b, seed=12, run_id="rollback")
    for _ in range(24):
        tick = s.step()
    t_fault = s.t
    before = next(e["value"] for e in tick["estimates"] if e["quantity"] == "vib.vel_rms")
    s.inject("acc_de", "loose_mount")
    rolled = None
    for _ in range(40):
        for ev in s.step()["events"]:
            if ev["type"] == "history_rolled_back" and ev["quantity"] == "vib.vel_rms":
                rolled = ev
        if rolled:
            break
    assert rolled is not None, "loose mount should be confirmed and history rolled back"
    val, t_val = s.engine.last_obs["vib.vel_rms"]
    assert t_val <= t_fault + 0.25            # the kept value predates the fault (one tick of slack)
    assert abs(val - before) / before < 0.1   # a healthy-level reading, not the damped loose-mount one
