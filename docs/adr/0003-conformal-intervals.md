# 3. Uncertainty from split conformal prediction, stratified, adapted online

**Decision.** Intervals are 90% split-conformal (CQR for the quantile models), calibrated on sessions or recordings not
used for training, stratified by method, number of missing sensors and data age (Mondrian), with a fallback chain to
coarser strata. Adaptive Conformal Inference adjusts the level online from shadow-mode misses. A stratum with fewer
than 30 scores uses its finite-sample quantile when that is finite (n >= 9 at 90%), never a fixed guess.

**Why.** Conformal coverage holds without assuming a noise model, and per-stratum calibration keeps a "two sensors
missing" interval from borrowing the confidence of the "all sensors present" case.

**Found the hard way.** The finite-sample rule replaced a ±2% fallback that made short phone calibrations far too
confident (see `disclosure/disclosure.md`).

**Physics rules (added after benchmark run 1).** Their residuals grow with the value: at fast head turns optical flow
and gyro differ by about 15%, while at rest they agree within a fraction of a degree. Their conformal scores are
therefore normalised, score = |y - v| / (1 + |v| / v0) with v0 the median |v| in calibration, and the half-width is
q (1 + |v| / v0) (normalised nonconformity scores, Lei et al. 2018). Coverage guarantees are unchanged; constant-width
intervals had made fast, healthy movement look like a disagreement.
