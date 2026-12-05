"""Recorded-data path on a small synthetic dataset (no download needed)."""

import numpy as np
import pytest
import yaml

from understudy import session as session_mod
from understudy.ingest.tabular import Table, TableSource
from understudy.onboard import collect_rows, make_profile, max_identical_run
from understudy.profiles import load_profile
from understudy.session import TableSession, replay
from understudy.train import fit_bundle

SENSORS = [
    {"id": "a", "column": "A", "label": "A", "quantity": "a.v", "qlabel": "A", "unit": "u"},
    {"id": "b", "column": "B", "label": "B", "quantity": "b.v", "qlabel": "B", "unit": "u"},
    {"id": "c", "column": "C", "label": "C (= A + B)", "quantity": "c.v", "qlabel": "C", "unit": "u"},
]


def synth(name: str, seed: int, n: int = 500, gap_at: int | None = None) -> Table:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    if gap_at is not None:
        t[gap_at:] += 20.0                     # a 20 s recording gap: every column silent at once
    a = 10 + np.cumsum(rng.normal(0, 0.05, n))
    b = 5 + 2 * np.sin(t / 40) + rng.normal(0, 0.02, n)
    c = a + b + rng.normal(0, 0.02, n)
    lab = np.where((t > 200) & (t < 260), "ANOMALY", "NORMAL")
    return Table(name, t, {"A": a, "B": b, "C": c}, lab)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    train = [synth(f"s/{i}", i) for i in range(4)]
    cal = [synth("s/cal", 50)]
    test = [synth("s/test", 99, gap_at=300)]
    session_mod.DATASETS["synthetic"] = train + cal + test
    d = make_profile("synthetic/1", "Synthetic", SENSORS, train, ["NORMAL", "ANOMALY"])
    path = tmp_path_factory.mktemp("p") / "synthetic.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    prof = load_profile(path)
    rows_tr = collect_rows(prof, train, 0)
    rows_ca = collect_rows(prof, cal, 100)
    bundle = fit_bundle(prof, rows_tr, rows_ca, log=lambda *a, **k: None, k_train=2, k_cal=3)
    bundle.manifest["sha256"] = "synthetic"
    yield prof, bundle
    session_mod.DATASETS.pop("synthetic", None)


def test_identical_run_breaks_at_gaps():
    v = np.array([1.0, 1, 1, 1, 2, 2])
    assert max_identical_run(v, np.array([0.0, 1, 2, 3, 4, 5])) == 3.0
    assert max_identical_run(v, np.array([0.0, 1, 30, 31, 32, 33])) == 1.0   # gap splits the run


def test_table_source_emits_every_row():
    tb = synth("x", 1, n=120)
    src = TableSource([tb], {"a": "A"}, loop=False)
    n = sum(len(src.step(1.0)[0].data) for _ in range(130))
    assert n == 120


def test_recording_gap_is_one_source_event(setup):
    prof, bundle = setup
    s = TableSession(prof, bundle, "synthetic", ["s/test"], run_id="gap")
    kinds = []
    for _ in range(480):
        kinds += [e["type"] for e in s.step()["events"]]
    assert kinds.count("source_offline") == 1 and kinds.count("source_online") == 1


def test_stuck_scalar_detected_by_run_length(setup):
    prof, bundle = setup
    s = TableSession(prof, bundle, "synthetic", ["s/test"], run_id="stuck")
    for _ in range(60):
        s.step()
    s.inject("b", "stuck")
    limit = prof.sensor("b").config["stuck_after_s"]
    states = [next(h for h in s.step()["health"] if h["sensor"] == "b") for _ in range(int(limit) + 10)]
    assert any(h["state"] == "FAILED" and h["reason"] == "STUCK" for h in states)


def test_table_session_replays_exactly(setup):
    prof, bundle = setup
    s = TableSession(prof, bundle, "synthetic", ["s/test"], seed=5, run_id="rec")
    for i in range(80):
        if i == 30:
            s.inject("a", "dropout")
        if i == 60:
            s.clear()
        s.step()
    tape = s.tape()
    assert tape["source"] == {"kind": "table", "dataset": "synthetic", "tables": ["s/test"]}
    list(replay(tape, prof, bundle))
    assert replay.last.session.engine.audit.head == tape["audit_head"]
