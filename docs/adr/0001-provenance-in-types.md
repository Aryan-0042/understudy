# 1. Provenance is enforced in code, not by convention

**Decision.** Every value the engine emits is an `Estimate` with a provenance: OBSERVED, DEGRADED, STALE or
AI_INFERRED. An Observed estimate can only be created with a `HealthyReading` token, which is minted only from a reading
of a sensor whose state is HEALTHY. Provenance is ordered as a lattice; anything computed from several inputs takes the
least trustworthy of them. Every label change is appended to a SHA-256 hash chain.

**Why.** The problem statement's hardest requirement is "never present inference as observation". A convention
(a flag someone sets) can be forgotten in one code path; a type rule cannot be bypassed without a test failing
(`tests/test_provenance.py` tries to forge one). The hash chain makes after-the-fact relabelling detectable.

**Cost.** Estimates are created only through `EstimateFactory`; a little ceremony in the engine.
