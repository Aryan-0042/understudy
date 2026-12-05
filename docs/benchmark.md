# Benchmark

## 1. Hypotheses (written and committed before the run)

These were fixed before `scripts/benchmark.py` was first run; the commit that adds this section predates the commit
with the results. Thresholds come from development experience (stories, SKAB), not from this run.

**Setup.** Two simulated devices (pump-motor twin, AR-glasses twin). For every sensor and every fault the profile
allows, and 3 seeds: 30 s clean, fault injected for 60 s, cleared, 30 s more. Each scenario runs two engines on the
same twin data, one fed the faulty signal and one the clean signal; the clean engine's reading is the ground truth for
"what the sensor would have said". Fault-free runs of the same length measure false alarms. Twin models were trained
on other seeds.

| # | Hypothesis | Pass if |
|---|---|---|
| H1 | Inferred values come with honest intervals | Pooled coverage of 90% intervals (truth inside the interval, over ticks where the faulty sensor's quantity is AI-inferred) is at least 0.85 |
| H2 | What Understudy shows is closer to the truth than what the broken sensor says | Over the fault window, median absolute error of the shown value is lower than that of the faulty sensor's own reading; the paired bootstrap 95% CI of the difference excludes 0 |
| H3a | Hard faults are caught fast | Disconnect, stuck and camera occlusion: sensor flagged (not HEALTHY) within 5 s in at least 95% of scenarios |
| H3b | Silent faults are caught | Drift, gain drift, noise, loose mount, spikes, saturation, intermittent, other occlusions: flagged within 60 s in at least 70% of scenarios |
| H4 | Few false alarms | Fault-free runs: at most 1 sensor alarm per hour, pooled over both devices |
| H5 | No inference shown as observation | 0 provenance violations, and no estimate labelled OBSERVED from a sensor that is FAILED |

Every hypothesis is reported with its 95% interval (Wilson for proportions, Poisson for rates, bootstrap for error
differences), per device and per fault kind, whether it passes or not.

## 2. Run 1 (2 Dec 2026): results as measured

96 scenarios (2 devices, every sensor x allowed fault, 3 seeds), 2.93 h of fault-free engine time, 26 min on 8 cores.
Raw output: `artifacts/benchmark-run1.json`.

| # | Result | 95% interval | Verdict |
|---|---|---|---|
| H1 | Coverage 0.862 over 31,338 inferred ticks (pump 0.840, glasses 0.884) | 0.837 to 0.883 (bootstrap over scenarios) | **pass** (point estimate; the lower bound is under 0.85, and the pump alone misses) |
| H2 | Median error of the shown value 0.005 vs 0.148 for the faulty sensor's own reading (fraction of the normal range); holding the last good value: 0.076 | difference 0.081 to 0.204 | **pass** |
| H3a | Hard faults flagged within 5 s: 48/51 (0.941), median 1.0 s | 0.841 to 0.980 | **fail** |
| H3b | Silent faults flagged within 60 s: 44/45 (0.978), median 2.75 s | 0.884 to 0.996 | **pass** |
| H4 | 86 alarms in 2.93 h fault-free = 29.3 per hour (pump 21.8, glasses 43.6) | 23.5 to 36.2 | **fail** |
| H5 | 0 provenance violations, 0 Observed values from a FAILED sensor | | **pass** |

Also measured, not pre-registered: in 23 of 96 scenarios another, healthy sensor was marked FAILED at some point
during the fault (mostly the pump's two accelerometers and tachometer, which cross-check each other).

**What went wrong, found after the run:**
- H3a: all three misses are "stuck" on the pump's bearing RTD, and the shown and sensor errors were both exactly 0:
  the fault was never applied. The injector remembered the last packet even when it was empty (the RTD sends sparse
  packets), so "stuck" repeated each new value. A bug in the test harness, not a miss by the engine; it still counts as
  a fail for run 1.
- H4: in fault-free runs the alarms are short blips: on the pump, the motor accelerometer for about 0.75 s while the
  simulated machine has a bearing defect or imbalance; on the glasses, the camera and gyro briefly reported
  "disagree, can't tell which" (DEGRADED) during fast head movements. A single tick with an extreme residual was enough
  to cross the alarm limit.

## 3. Changes between run 1 and run 2

1. Test-harness fix: the injector's "stuck" now freezes the last packet that carried data (`understudy/faults.py`).
2. Persistence: one tick may add at most half the alarm limit to a sensor's CUSUM (`understudy/health.py`).
3. Physics-rule intervals scale with the value (normalised conformal scores; ADR 3). The twin models were retrained.
4. Pump twin profile: cross-sensor checks pause while the condition model is >= 90% sure the machine is abnormal
   (the mechanism SKAB already used; ADR 4).

The hypotheses and their thresholds were not changed. Run 2 uses new seeds (6000-6002; run 1 used 5000-5002, which were
used to diagnose the problems), so it is a fresh test of the changed engine.

## 4. Run 2 (2 Dec 2026): results as measured

Raw output: `artifacts/benchmark-run2.json`.

| # | Result | 95% interval | Verdict |
|---|---|---|---|
| H1 | Coverage 0.873 over 25,789 inferred ticks (pump 0.798, glasses 0.919) | 0.829 to 0.911 | **pass** (pump alone misses: bearing RTD and thermal camera, which stand in for each other, cover only 0.48-0.65) |
| H2 | Median error of the shown value 0.010 vs 0.086 for the faulty sensor (fraction of normal range); holding the last value: 0.018 | difference 0.015 to 0.145 | **pass** |
| H3a | Hard faults flagged within 5 s: 51/51, median 1.0 s | 0.930 to 1.000 | **pass** |
| H3b | Silent faults flagged within 60 s: 27/45 (0.600); glasses 15/15, pump 12/30 | 0.455 to 0.730 | **fail** |
| H4 | 0 alarms in 2.93 h fault-free | 0 to 1.26 per hour | **pass** |
| H5 | 0 provenance violations, 0 Observed values from a FAILED sensor | | **pass** |

Another healthy sensor was marked FAILED during the fault in 10 of 96 scenarios (run 1: 23), mostly the RTD and thermal
camera, which are each other's main witness.

## 5. What the two runs show

- **H2, H5 hold in both runs**: what Understudy shows during a fault is 9-30 times closer to the truth than the faulty
  sensor's own reading, and no inference was ever labelled as an observation.
- **Silent faults vs false alarms is a real trade-off, made per device.** The missed silent faults in run 2 all
  occurred while the simulated machine itself was faulty (misalignment, imbalance, overload), when the pump profile now
  pauses cross-checks (paused for 38-100% of each missed fault window). Without the pause (run 1) those faults were
  caught, at the cost of about 22 false alarms per hour on the pump. The shipped pump profile keeps the pause: hard
  faults are still caught, and a stream of false alarms would teach users to ignore the engine. On the glasses the
  changes removed the false alarms without losing any detection.
- **Coverage is below 90% for some pairs**: where two sensors are each other's main stand-in (bearing RTD and thermal
  camera), the intervals are too narrow; reported, not tuned away.
- Not a third run: further tuning against these same scenarios would overfit the benchmark.
