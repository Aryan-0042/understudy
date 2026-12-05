# 2. A fixed estimation chain: physics, then learned model, then history, then prior

**Decision.** For each quantity, try in order: a physics rule whose input sensors are all healthy (e.g. shaft speed
from the 1x vibration peak; turn rate from optical flow), a LightGBM quantile model over the healthy sensors' features,
the last good value (with an age-dependent interval), and the training distribution. The first that applies is used,
and the trace of all candidates is kept for the Engine view.

**Why.** Physics is exact where it applies and does not drift with the training data; a learned model covers
quantities with no closed-form relation; history and prior make the engine degrade gracefully instead of going blank.
A fixed order keeps behaviour explainable: the UI can say exactly why a value came from where it did.

**Alternatives.** One end-to-end multimodal network: harder to explain, needs far more data, and cannot tell the user
which sensor a value depends on.
