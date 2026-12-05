"""Sanity check: run the pump twin and print the features each sensor yields, per state."""

import time

import numpy as np

from understudy.features import Window, extract
from understudy.profiles import load_profile
from understudy.sim.machine import MachineTwin, Segment

prof = load_profile("profiles/pump-motor-twin.yaml")
for state in ["NORMAL", "IMBALANCE", "MISALIGNMENT", "BEARING_OUTER_RACE", "OVERLOAD", "OFF"]:
    twin = MachineTwin([Segment(1e9, state, 0.7)], seed=1)
    pkts = []
    t0 = time.perf_counter()
    for _ in range(12):          # 3 s
        pkts += twin.step(0.25)
    gen_ms = (time.perf_counter() - t0) * 1000
    truth = twin.truth()
    row = {}
    t0 = time.perf_counter()
    for s in prof.sensors:
        ps = [p for p in pkts if p.sensor == s.id]
        t_end = twin.t
        t_start = t_end - s.window_s
        if s.modality in ("pulse",):
            times = np.concatenate([p.data for p in ps])
            w = Window(s.id, t_start, t_end, 0, times, times)
        elif s.modality == "scalar":
            vals = np.concatenate([p.data for p in ps]); times = np.concatenate([p.times for p in ps])
            m = times >= t_start
            w = Window(s.id, t_start, t_end, 0, vals[m], times[m])
        elif s.modality == "thermal_image":
            fr = np.concatenate([p.data for p in ps]); times = np.concatenate([p.times for p in ps])
            m = times >= t_start
            w = Window(s.id, t_start, t_end, 0, np.zeros(0), times[m], fr[m])
        else:
            x = np.concatenate([p.data for p in ps])
            n = int(s.window_s * s.rate_hz)
            w = Window(s.id, t_start, t_end, s.rate_hz, x[-n:], None)
        v, q = extract(s.modality, w, s.config)
        row[s.id] = {k: round(val, 3) for k, val in v.items()}
    feat_ms = (time.perf_counter() - t0) * 1000
    print(f"\n== {state}  truth rpm={truth.rpm:.1f} load={truth.load:.2f} T={truth.bearing_temp:.1f}  gen {gen_ms:.0f} ms/3s, features {feat_ms:.0f} ms")
    for k, v in row.items():
        print(f"  {k:9s} {v}")
