# 8. A live phone, calibrated from its own data, with an out-of-distribution guard

**Decision.** The phone streams from a web page (no app). A 60-180 s recording calibrates it: the gyro axis that best
matches the camera's horizontal optical flow is yaw, its sign follows, and the slope gives the camera's effective field
of view; the models are then trained on that phone's data. Learned cross-checks are skipped while their inputs are
outside what the calibration recording covered; physics checks always run.

**Why.** Phones differ and are held differently, so datasheet values would be guesses. The guard came from a real
failure: a phone calibrated while sitting, then carried while walking, had healthy sensors accused by learned checks
that had never seen walking.
