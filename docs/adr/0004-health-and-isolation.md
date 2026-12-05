# 4. Health: hard rules, CUSUM with hysteresis, leave-one-out isolation, sequential tie-breaking

**Decision.** A sensor fails at once on hard evidence (no data, stuck, saturated, blocked view). Silent faults are
found by comparing each sensor with what the others predict; the standardised residual feeds a CUSUM (Page 1954) with
thresholds calibrated by running the engine on clean data, and with hysteresis so states do not flicker. Isolation
drops one suspect at a time to see whose removal explains the disagreement. When two sensors explain each other away,
the pair is reported AMBIGUOUS and a sequential probability ratio test (Wald 1945) over the remaining sensors decides,
judged only on the quantities actually in dispute. A returning sensor is on probation until its readings land inside
the engine's own inferred range.

**Why.** Each part answers a failure seen in testing: CUSUM catches slow drifts a threshold misses; isolation stops one
broken sensor from dragging healthy ones down; the ambiguous state is honest when there are only two witnesses;
probation stops a still-broken sensor from slipping back in.

**Persistence (added after benchmark run 1).** One tick may add at most half the alarm limit to the CUSUM, so a single
extreme residual (a window straddling a sudden change) cannot raise an alarm alone; it needs at least 0.75 s. Device
profiles can also pause cross-checks while the condition model is sure the machine itself is abnormal (used for SKAB
and the pump twin): a machine fault changes how sensors relate, which is not a sensor fault. Hard checks keep running.
