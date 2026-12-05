# Disclosure

## Third-party software
numpy, scipy, LightGBM, scikit-learn, pydantic, PyYAML, FastAPI, uvicorn, orjson (runtime); cryptography (optional,
self-signed certificate for the phone link); pytest, hypothesis, ruff, mypy (dev). Web: React, Vite, qrcode (MIT), MediaPipe Tasks Vision 0.10.14 (Apache-2.0; face tracker for the webcam device, its
model file fetched from Google's public model storage on first use).
Licences: BSD / MIT / Apache-2.0 (checked at pin time).

## Methods re-implemented from the literature (inspired-by, not copied code)
- Split conformal prediction; CQR (Romano, Patterson & Candès, NeurIPS 2019); Mondrian strata;
  missing-data augmentation for conformal prediction with missing values (Zaffran et al., ICML 2023).
- Adaptive Conformal Inference (Gibbs & Candès, NeurIPS 2021).
- Modality dropout / masked training (Neverova et al., ModDrop, TPAMI 2016).
- CUSUM change detection (Page, 1954).
- HMM forward filtering (Rabiner, 1989).
- Sensor fault taxonomy (Ni et al., ACM TOSN 2009).
- Vibration diagnostics: 1X/2X/bearing defect frequencies (standard practice; Fluke and bearing-maker references).

## Simulated devices ("twins")
Datasheet figures used: TDK ICS-43434 (mic), PCB 603C01 (accelerometer), FLIR Lepton 3.5 (thermal camera),
TDK ICM-42688-P (IMU, glasses twin). Values marked [A] in the source are assumptions. Twins are not validated
against physical devices; every simulated screen and API response is labelled SIMULATED.

## Datasets
- **SKAB, Skoltech Anomaly Benchmark** (Katser & Kozitsin, 2020), GPL-3.0, https://github.com/waico/SKAB.
  Used for **evaluation only**. It is never committed or bundled: `scripts/get_skab.py` downloads it into the
  git-ignored `data/` folder. The model trained on it (`artifacts/skab-pump/bundle.pkl`) is git-ignored too; only
  its manifest and the readiness report (metrics, no data) are committed.
  Split by whole recording (never by row), fixed in `understudy/onboard.py` (`SKAB_SPLIT`): train / calibrate /
  held-out test. Every number in `readiness.json` and on the Readiness page is on the held-out recordings.
  Screens and API responses for this device are labelled RECORDED, and the truth panel shows the dataset's own
  anomaly label, which the engine never sees.

## Known limitations found while building (kept visible on purpose)
- Some SKAB quantities cannot be inferred from the other sensors (pressure, voltage); the Readiness page says so.
- On held-out SKAB recordings, some 90% intervals cover less than 90% (recording-to-recording drift exceeds what the
  calibration recordings showed). Reported, not tuned away.
- Fixed 28 Nov: "last good value" used to include readings from the seconds before a silent fault was detected; it
  now rolls back to before the disagreement began (tests/test_history_rollback.py).
- SKAB false alarms on held-out recordings went 9.75 -> 6.61 -> 2.44 -> 2.44 -> 1.74 per hour over five runs; each change is listed in
  readiness.json ("history") and on the Readiness page. The remaining ones are mostly on the quantised flow meter.
  Run 1's injected "noise" was near zero on 1 Hz sensors (a bug in the test, not the engine); fixed in run 2.

- Benchmark run 1 (2 Dec, pre-registered hypotheses in `docs/benchmark.md`) failed two of six hypotheses: 29 false
  alarms per hour on fault-free twin runs, and 94% (target 95%) of hard faults caught, because the fault injector's
  "stuck" did nothing on sparse sensors (a test-harness bug). Changes for run 2, all listed in `docs/benchmark.md`:
  the injector fix, a persistence limit on the CUSUM, value-scaled (normalised) conformal intervals for physics rules,
  and the anomaly-aware cross-check pause on the pump twin. Run 2 uses new seeds.

## AR-glasses twin
- Camera: perspective view of a **procedurally generated** café panorama (not a photograph) at 240x180, 15 fps.
  The partner's face is an **original** anime-style drawing made in code; its lips follow the voice envelope.
- Face detection is **render-aware**: normalised cross-correlation against that same drawn face. It is not a general
  face detector and would not find real faces; a live-webcam face mode would need a real detector.
- Voice: **speech-like synthetic audio** (glottal pulse train through vowel formants, 4 Hz syllable rhythm,
  turn-taking pauses). It contains no words, so the glasses never show captions, only "speaking / quiet" and where.
- IMU figures from the TDK ICM-42688-P datasheet (noise densities, zero-rate offset range); mic full scale as
  ICS-43434. Mic layout, partner distance and café noise level are assumptions.
- Ambiguous pairs are resolved with a sequential probability ratio test (Wald, 1945) over the remaining witnesses,
  judged only on the quantities in dispute.

## Live phone
- A real phone streams its camera (160x120 grayscale, 10 fps), DeviceMotion (resampled on the phone to 100 Hz) and
  microphone (16 kHz, echo cancellation / noise suppression / auto gain off) from a web page to the computer running
  Understudy. Nothing leaves that computer. Data is kept in memory; it is written to the git-ignored `data/live/` only
  when the user calibrates or saves a tape.
- **Calibration** (`understudy/onboard_live.py`) is per phone, from a 60-180 s recording: the gyro axis that best
  matches the camera's horizontal optical flow is taken as yaw, and the slope gives the camera's effective field of
  view. Condition labels (STILL / HANDHELD / WALKING) come from documented motion rules, not ground truth.
  Validated on a fake phone (AR-glasses twin data with yaw hidden on another axis and sign): axis and sign recovered,
  field of view 84-86° against the twin's true 90°. First real phone (28 Nov, 90 s, the author's
  phone held sideways): yaw = gyro axis 1, correlation 0.93 with the camera, field of view 69.2°, gyro-vs-camera
  residual 6.8 °/s, all three motion conditions seen. Plausible, but not checked against an independent reference.
- `scripts/fake_phone.py` streams twin data through the same socket for demos and tests; such a session still shows
  LIVE because the server cannot tell. Say so whenever it is used.
- Self-signed certificate (`scripts/serve_live.py`): phones only share sensors with https pages. The https port listens
  on the local network; a 6-character pairing code is required to stream.
- Two engine changes came out of this work and apply to every device:
  1. Calibration strata with 9-29 scores now use their finite-sample conformal quantile. Before, a stratum under 30
     scores fell back to a fixed guess (for physics rules ±2% of the value), which was far too confident on short
     calibrations. Twin stories and tests are unchanged; SKAB was re-run (run 4 in its history) and its held-out
     numbers came out identical (2.44 false alarms/h; detection 16, 14, 12, 14 of 16).
  2. Optional out-of-distribution guard (profile `engine.ood_guard`, on for the phone): a learned cross-check is
     skipped while its input features are outside the range seen in training, and the console says which. Found when a
     phone calibrated while sitting was then carried while walking: the learned "shake" checks accused healthy
     sensors. Physics checks and the owner's own reading are never excused.

## Ask the engine (local LLM)
- Model: Qwen3-4B (Apache-2.0) through Ollama, running on the author's computer (RTX 3050 6 GB). With Ollama no cloud API
  is used; the question and the session data never leave the machine. Temperature 0.2. Thinking mode on: with it off, this model's
  reasoning leaked into the answer (slower, full of scratch numbers); with it on, the reasoning goes to a separate
  field that is discarded, and only the final answer is shown and checked.
- The model sees the session only through read-only tools over a frozen snapshot (sensor health, readings with
  provenance, how a value was produced, recent events, a history summary, outage reports). It cannot inject faults or
  change anything.
- Its answers are not trusted: a validator (`understudy/agent.py`) checks every number against what the tools returned,
  and requires every AI-inferred value to be called inferred/estimated in the same sentence. One retry with the
  validator's findings; the result is shown with the check, number by number. The validator checks numbers and
  provenance wording only; it does not judge whether the explanation itself is right.
- Evaluation: `scripts/eval_agent.py` (fixed scenarios and questions, results in `artifacts/agent-eval.json`, earlier
  runs kept in its `history`). Run 3 (2 Dec): 9/11 first drafts and 11/11 final answers pass the validator, median 29 s.
  Run 4 (3 Dec, first run with token counts): 9/11 and 9/11. Both failures were correct answers wrongly flagged by the
  attribution check added that day ("speech activity" was not recognised as `speech.activity`; "view" matched the label
  "Partner in view"); the retries then hit the 150 s limit. Validator fixed, with a regression test. Run 5 (3 Dec):
  10/11 and 11/11, median 17 s; per answer typically 1 model call, about 1,900 tokens in and 650 out (the output
  includes the discarded reasoning), 38 tokens/s on an RTX 3050 6 GB laptop GPU, model fully in GPU memory (3.9 GB).
  The validator does not judge the explanation itself: run 5 still contains a wrong reading of a 90% interval as
  "90% confidence" that someone is in view.
- Google Gemini as an option (added 3 Dec): for computers without a local model, a free Gemini API key can be pasted
  into the Ask panel (or set as `GEMINI_API_KEY`). Same tools, validator and retry. The question and the tool results
  are then sent to Google (free-tier data may be used to improve Google's products); the console says so, and Ollama is
  used whenever it is available. The key is kept in the server's memory only. Request format, thought signatures, tool
  pairing and the fallbacks are tested against a fake endpoint (`tests/test_gemini.py`).
- First real Gemini runs (3 Dec, author's free key): `gemini-3.8-flash` answered most calls with HTTP 503 ("high
  demand"), sometimes after 20-30 s, and one call exceeded the 60 s limit, which the first version did not handle
  (fixed: busy, slow or unreachable models fall through to the next). Evaluation with `gemini-3.5-flash-lite`
  (`artifacts/agent-eval-gemini.json`): 11/11 first drafts and final answers pass the validator, median 10 s, slowest
  30 s; per answer 2 model calls, about 3,600 tokens in and 60 out. Flash-Lite is therefore the default, 3.8 Flash the
  fallback. One answer wrote times as LaTeX (`$t = 4.5\text{ s}$`); answers are now converted to plain text.

## Webcam device with face tracker (added 2 Dec)
- "You, live": this computer's webcam and microphone plus a face tracker (MediaPipe Face Landmarker, Apache-2.0) running
  in the browser. The tracker sends, per frame: face present, jaw opening (its `jawOpen` blendshape), face position,
  and whether the camera image is flat (covered). It is a real, general face tracker, unlike the glasses twin's
  render-aware detector.
- Calibrated on the user like the phone (labels TALKING / LISTENING / AWAY from documented rules on the data).
  Then muting the microphone makes it FAILED (digital silence is a stuck signal) and "someone speaking" is inferred from
  lip motion, labelled, never captioned. Checked on fake-webcam data (the glasses twin's partner stands in for a person)
  in `tests/test_live.py`; the browser path was checked in headless Edge with its fake camera (no face in it).
- Not yet checked on a real person by an independent reference.

## Code review fixes (3 Dec)
A review of the code found failure modes that the tests did not cover; fixed, each with a regression test in
`tests/test_hardening.py`: a session that crashed froze silently (now logged, shown to viewers and reported by
`/v1/healthz`); uploaded tapes were not validated before replay; a calibration that failed halfway could leave a new
profile next to an old model (now built in a scratch folder and moved in only on success; model, profile, recording and
report files are written atomically); live sessions counted time in steps, which drifted from the phone clock when the
computer was busy (now real elapsed time, recorded per step so replays stay exact); profiles with a misspelled rule or
feature, or a renamed sensor that a physics rule needs, now fail when loaded; the "shaft is turning" check no longer
depends on one sensor name; a stalled viewer can no longer hold up a session; dropped phone packets are counted; asking
the assistant has an overall time limit; and its validator now catches a correct number attributed to the wrong reading.
Security findings from the same review (static-file path containment, local-network exposure) are not fixed yet.

## Running it on a judge's computer (3 Dec)
One-command start scripts (`run.ps1` for Windows, `run.sh` for macOS/Linux) set up Python with uv or plain pip, use the
prebuilt web console and the two twins' trained models (now committed, so a fresh clone needs no Node.js and no
training), and fall back to training or building only when those are missing. The webcam face tracker loads its
runtime from the jsDelivr CDN when the console was not built locally. Checked on fresh clones: Windows with pip only (no
uv), a clean `python:3.12-slim` Linux container with pip, the same container with the models deleted (both retrain), and
Ubuntu without `python3-venv` (the script stops with the fix). Found and fixed on the way: scikit-learn had been removed
as unused, but LightGBM's `LGBMRegressor`, which training uses, needs it; the full test suite caught it.

## Changes after trying the console (4 Dec)
- While a fault is injected, the console shows what the broken sensor really measured next to the engine's estimate,
  with the error and whether it falls inside the 90% range. The session keeps a copy of each raw packet before the fault
  injector touches it; the engine never receives it (`tests/test_actual.py` checks that the audit chain is identical
  with and without the copy). Not every estimate lands inside its range; the console shows those as they are.
- Stories now stop at the end of each chapter until the viewer presses Next; auto-advance is a switch. A first attempt
  kept the simulation running while waiting, and a new test showed that three stories then made claims that were no
  longer true (the twins follow a timed script, so a long wait changed what happened later). Waiting now stops the
  session clock instead, so a story plays exactly as in auto mode (`tests/test_story_and_replay.py`).
- "End story" hides the story bar at once instead of after the new session starts.
- Phone pairing (5 Dec): the https certificate package was an optional extra, and every plain `uv run` removed it
  again, so phone mode failed with a missing module. It is now a normal dependency, `run.ps1 -Phone` / `./run.sh --phone`
  start phone mode, and the pairing card no longer shows a QR code that points at the phone's own localhost when phone
  mode is off; it says how to turn it on.

## Bug scan (5 Dec)
A scripted scan ran every sensor of the three recorded/simulated devices through every fault kind (180 runs), checked
each tick (all readings present, finite values, value inside its own range, the "actual" line only during a fault),
replayed four tapes per device, and probed every API route, including all eight stories stepped with Next and then
replayed. No tick broke an invariant and every replay matched its audit chain. Fixed:
- A healthy pump session crashed after about 4.7 minutes (seen while the server ran during the scan): the vibration
  peak search fitted a parabola to a bin on a slope at the edge of its band, the fit blew up and `log10(0)` raised.
  The fit is now kept within half a bin; the captured spectrum is a regression test, and six new 10-minute sessions
  ran without a failure. As a safeguard, a numeric error in one sensor's feature code now costs that sensor the tick
  (handled like a gap and logged once) instead of ending the session.
- A phone that lost Wi-Fi or locked its screen reconnected before the server noticed the old socket was gone, was
  refused as "another phone", and stopped retrying. The newest connection now takes over the code
  (`tests/test_live.py`).
- A fault with a negative or NaN duration was accepted, and the saved tape then failed to load; such faults are now
  refused. A NaN anywhere in a request gave a 500 instead of a 422.
- After a server restart an open console froze with only a red dot; it now says the session is gone and offers to
  start a new one.
- The USB pairing hint always said port 8000; SKAB data was looked up relative to the working directory; unknown
  `/v1/` paths returned the console page instead of a 404; the story countdown wrapped a lone "s".
Not changed: in 3 of the 180 runs a healthy sensor was also marked failed (wrong blame), the same limitation the
benchmark reports (10 of 96 scenarios). Soft faults on the 1 Hz SKAB recordings are often not flagged within the scan's
12-second window; the readiness page reports detection over longer windows.

## Setup with nothing installed (5 Dec)
- `run.ps1` no longer needs Python to be installed. If uv is missing it downloads the official uv release into the
  project's `.tools\` folder, and uv fetches Python 3.12 (pinned in `.python-version`) if needed. Measured on this
  laptop with uv and Python hidden and empty caches: 66 s from nothing to a running server; later starts 6 s.
- If that download is not possible, the script falls back to pip with an installed Python, and now also finds one
  that is not on PATH (python.org's and the Python install manager's default folders, `py -3`). Before, a Python
  installed without "Add python.exe to PATH" and without the launcher was reported as missing. Tested with the
  download blocked and Python hidden from PATH: found, installed with pip in about 2 minutes, served.
