import pytest
from hypothesis import given
from hypothesis import strategies as st

from understudy.contracts import Provenance, SensorState, join_all
from understudy.provenance import AuditLog, EstimateFactory, HealthyReading, ProvenanceError, mint_reading

provs = st.sampled_from(list(Provenance))


@given(provs, provs)
def test_join_is_monotone_and_commutative(a, b):
    j = a.join(b)
    assert j >= a and j >= b
    assert j == b.join(a)


@given(st.lists(provs, min_size=1))
def test_any_inferred_input_taints_the_result(items):
    out = join_all(items)
    if Provenance.AI_INFERRED in items:
        assert out == Provenance.AI_INFERRED
    assert out == max(items)


def test_cannot_forge_a_healthy_reading():
    with pytest.raises(ProvenanceError):
        HealthyReading("cam", SensorState.HEALTHY, 0.0, 1.0)


def test_failed_sensor_cannot_be_observed():
    with pytest.raises(ProvenanceError):
        mint_reading("cam", SensorState.FAILED, 0.0, 0.0)


def test_observed_requires_token_for_the_same_sensor():
    f = EstimateFactory()
    tok = mint_reading("rtd", SensorState.HEALTHY, 1.0, 0.9)
    with pytest.raises(ProvenanceError):
        f.observed(tok, t=1.0, quantity="hotspot.temp", owner="thermal", value=50.0, unit="C")
    e = f.observed(tok, t=1.0, quantity="bearing.temp", owner="rtd", value=50.0, unit="C")
    assert e.provenance == Provenance.OBSERVED


def test_degraded_sensor_gives_degraded_provenance():
    f = EstimateFactory()
    tok = mint_reading("rtd", SensorState.DEGRADED, 1.0, 0.5)
    assert f.observed(tok, t=1, quantity="q", owner="rtd", value=1, unit="").provenance == Provenance.DEGRADED


def test_inferred_must_name_sources_and_exclude_owner():
    f = EstimateFactory()
    with pytest.raises(ProvenanceError):
        f.inferred(t=0, quantity="q", owner="a", value=1, lo=0, hi=2, unit="", inferred_from=(), age_s=0,
                   method="m", stratum="s", reliability=0.5)
    with pytest.raises(ProvenanceError):
        f.inferred(t=0, quantity="q", owner="a", value=1, lo=0, hi=2, unit="", inferred_from=("a",), age_s=0,
                   method="m", stratum="s", reliability=0.5)


def test_stale_only_under_one_second():
    with pytest.raises(ProvenanceError):
        EstimateFactory().stale(t=0, quantity="q", owner="a", value=1, unit="", age_s=1.5, reliability=0.5)


def test_audit_chain_detects_tampering():
    log = AuditLog("run-x")
    for i in range(10):
        log.append({"i": i, "type": "state_change"})
    ok, bad = AuditLog.verify(log.entries, log.genesis)
    assert ok and bad is None
    log.entries[4]["event"]["type"] = "edited"
    ok, bad = AuditLog.verify(log.entries, log.genesis)
    assert not ok and bad == 4
