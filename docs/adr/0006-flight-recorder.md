# 6. Deterministic sessions and a flight-recorder tape

**Decision.** Sources and the fault injector are seeded and the engine reads no clock except to time itself, so a
session is fully described by (profile, model hash, source spec, seed, timed actions). Live phone sessions record the
packets each engine step received. A tape replays to the identical hash-chained audit log, and the UI shows whether it
matched.

**Why.** Judges and engineers can re-run exactly what was shown, and any behaviour can be turned into a regression test.
