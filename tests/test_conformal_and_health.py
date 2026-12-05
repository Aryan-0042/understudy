import math

import numpy as np

from understudy.contracts import SensorState
from understudy.health import HealthParams, SensorMonitor
from understudy.infer.conformal import ACI, ScoreTable, conformal_quantile
from understudy.profiles import SensorSpec


def test_split_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(300):
        cal = np.abs(rng.normal(size=199))
        q = conformal_quantile(cal, 0.1)
        hits.append(abs(rng.normal()) <= q)
    cov = np.mean(hits)
    assert 0.86 <= cov <= 0.94          # 1-alpha = 0.9, binomial noise for 300 trials


def test_conformal_quantile_index_and_infinity():
    assert conformal_quantile(np.arange(1, 200), 0.1) == 180   # k = ceil(200*0.9) = 180
    assert math.isinf(conformal_quantile(np.arange(5), 0.1))  # too few points for a finite interval


def test_aci_moves_alpha_in_the_right_direction():
    a = ACI(target_alpha=0.1, gamma=0.01)
    for _ in range(20):
        a.update("k", covered=False)
    assert a.get("k") < 0.1          # misses -> lower alpha -> wider intervals
    b = ACI(target_alpha=0.1, gamma=0.01)
    for _ in range(20):
        b.update("k", covered=True)
    assert b.get("k") > 0.1


def _mon(**kw):
    spec = SensorSpec("acc", "acc", "vibration", window_s=2, timeout_s=0.75)
    return SensorMonitor(spec, HealthParams(cusum_k=1.5, cusum_h=10, **kw))


def test_no_data_fails_quickly_and_recovers_after_probation():
    m = _mon()
    q = {"present": 1.0}
    t = 0.0
    for _ in range(4):
        m.update(t, 0.1, q, 0.0, {}); t += 0.25
    m.update(t, 1.0, {}, 0.0, {}); t += 0.25
    assert m.state == SensorState.FAILED
    states = []
    for _ in range(20):
        states.append(m.update(t, 0.1, q, 0.0, {}).state); t += 0.25
    assert SensorState.RECOVERING in states and states[-1] == SensorState.HEALTHY


def test_cusum_catches_small_persistent_disagreement_but_not_noise():
    m = _mon()
    t = 0.0
    rng = np.random.default_rng(1)
    for _ in range(400):                      # healthy: z mostly below k
        m.update(t, 0.1, {"present": 1.0}, abs(rng.normal(0, 0.6)), {}); t += 0.25
    assert m.state == SensorState.HEALTHY
    for _ in range(12):                       # persistent z = 3 -> +1.5 per tick -> alarm within ~7 ticks
        m.update(t, 0.1, {"present": 1.0}, 3.0, {}); t += 0.25
    assert m.state == SensorState.FAILED and m.reason == "INCONSISTENT"


def test_hysteresis_no_flicker_on_borderline_quality():
    m = _mon()
    t = 0.0
    seen = set()
    for i in range(40):
        q = {"present": 1.0, "saturation": 0.02 if i % 2 else 0.0}   # alternating bad/good every tick
        seen.add(m.update(t, 0.1, q, 0.0, {}).state); t += 0.25
    assert SensorState.FAILED not in seen


def test_small_stratum_uses_finite_sample_quantile_not_a_guess():
    t = ScoreTable()
    t.add("physics|r", np.linspace(0.1, 2.0, 20))       # fewer than min_n (30), more than 9
    q, s, n = t.quantile("physics|r", 0.1)
    assert (s, n) == ("physics|r", 20) and q == conformal_quantile(np.linspace(0.1, 2.0, 20), 0.1)
    t.add("tiny", [0.5] * 5)                              # too few for a finite 90% quantile
    assert math.isinf(t.quantile("tiny", 0.1)[0])
    t.add("big", np.ones(40))                             # a full stratum in the fallback chain still wins
    assert t.quantile("physics|r", 0.1, ("big",))[1] == "big"
