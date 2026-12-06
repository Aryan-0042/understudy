# Understudy

**When a sensor fails, Understudy fills in, and always tells you it's filling in.**

A universal missing-sensor engine for SNH'26 AI track, problem SNH-AI-04 "SenseFusion". It watches every sensor of a
device, notices on its own when one breaks (including faults that send no error, like a loose mount or a slow drift),
estimates what that sensor would have said from the ones still working, gives a calibrated 90% range, and never shows
an estimate as a measurement. When the sensor comes back, it has to prove itself before it is trusted again.

One engine; each device is a profile file. Five devices are included:

| Device | Source | Sensors |
|---|---|---|
| Pump-motor twin | simulated, datasheet-grounded | tachometer, 2 accelerometers, microphone, current clamp, bearing RTD, thermal camera |
| AR-glasses twin | simulated, datasheet-grounded | head camera, IMU, 5-microphone array |
| SKAB water-circulation testbed | **real recordings** (held-out) | 8 industrial sensors at 1 Hz |
| Your phone | **live** | camera, gyro + accelerometer, microphone, streamed from its browser |
| You, at the webcam | **live** | webcam, face tracker (MediaPipe, in the browser), microphone |

![Console: the tachometer is cut; shaft speed is inferred from vibration, orange and hatched, with its interval](docs/img/console-tacho.png)

## Preview in your browser

**https://aryan-0042.github.io/understudy/** opens a **preview** (also the website link at the top of this repository): the real console replaying runs recorded from
the real engine (the eight guided stories on the two twins), plus the How-it-works, Checklist and SKAB Readiness pages
with the measured results. Nothing in the preview is computed live, and it says so on every page. Break, Repair, Ask
the engine, tapes and the live phone or webcam need the engine itself: run it locally as below (one command).
The recordings are made by `scripts/record_preview.py`; `.github/workflows/preview.yml` publishes them with GitHub Pages.

## Try it in 5 minutes

**Windows:** nothing to install first, only an internet connection for the first run. If [uv](https://docs.astral.sh/uv/)
is not installed, the script downloads it into the project's `.tools\` folder (no admin rights, nothing system-wide),
and uv fetches Python 3.12 if the computer has none. **macOS / Linux:** Python 3.11 or newer
([python.org](https://www.python.org/downloads/)), or uv. Either way the web console and the trained models come with
the repository, so there is no Node.js step and no training wait.

| Your computer | Run this in the project folder | Then |
|---|---|---|
| **Windows** | `powershell -ExecutionPolicy Bypass -File run.ps1` | the console opens at http://localhost:8000 |
| **macOS / Linux** | `./run.sh` (or `bash run.sh`) | the console opens at http://localhost:8000 |
| **Docker** | `docker build -t understudy . && docker run --rm -p 8000:8000 understudy` | open http://localhost:8000 |

The first run sets everything up (about a minute with uv, measured on Windows from nothing: uv, Python and every
package; a few minutes with plain pip). Later starts take seconds. Stop with Ctrl+C; run the same command to start again.

**A two-minute tour**

1. On the home page, press **Play a one-minute story**: a tachometer cable is cut; watch the engine notice, work out
   the speed from vibration (orange = AI-inferred, with a range) and re-admit the sensor when it is repaired. The
   story stops after each chapter until you press **Next chapter** (or the → key); tick *Auto-advance* to let it run.
2. Open **How it works** in the header: the idea, one failure step by step, the engine, and the measured results.
3. Open the **AR-glasses twin**, press **Break** on the microphones and pick *occluded*: the glasses still know someone
   is talking, from lip motion, and say they cannot hear. While a fault is injected, each affected reading also shows
   what the sensor really measured (a thin line and "Actual"), so you can see how close the estimate is. The engine
   never sees that value; the demo knows it only because it injected the fault.
4. Open **Checklist**: each SNH-AI-04 requirement, how it is met, and a story that shows it.

**If something goes wrong**

| Symptom | Fix |
|---|---|
| macOS: *LightGBM could not load* | `brew install libomp`, then run again |
| Windows: *LightGBM could not load* | install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| Linux: *LightGBM could not load* | `sudo apt-get install libgomp1` |
| Ubuntu/Debian: *ensurepip is not available* | `sudo apt-get install python3-venv`, or install [uv](https://docs.astral.sh/uv/getting-started/installation/), which needs nothing else |
| *Port 8000 is in use* | `PORT=8080 ./run.sh`, or on Windows `$env:PORT = 8080` before `run.ps1` |
| Windows blocks the script | use the exact command above (`-ExecutionPolicy Bypass` applies to this run only) |
| Windows: *could not download uv* (offline, proxy) | install Python 3.12 from [python.org](https://www.python.org/downloads/) with the default options and run again; the script then uses pip |

**Optional extras** (the demo does not need them): real recordings (SKAB, about 15 minutes to download and
onboard), Ask the engine (paste a free [Gemini API key](https://aistudio.google.com/apikey) into the Ask panel, or run a
local model through [Ollama](https://ollama.com), about 2.5 GB, a GPU helps), and your
own phone or webcam as live sensors. Commands are in [Run it](#run-it) below and are printed by the run script.

## What it does, against the problem statement

| SNH-AI-04 asks for | How Understudy does it | Where to see it |
|---|---|---|
| Detect missing or degraded modalities | Per-sensor checks (no data, stuck, saturated, blocked view) plus a cross-sensor residual with CUSUM and hysteresis for silent faults | Story "A fault that sends no error" |
| Estimate reliability of the rest | State and reliability per sensor; leave-one-out isolation; when two sensors contradict each other it says so, and a sequential evidence test over the other sensors decides | Story "Glasses: the gyro starts to drift" |
| Temporary representation of missing data | Per quantity: physics rule, then quantile ML model over healthy sensors, then last good value, then training prior | Engine view: Stages / Live flow |
| Quantify uncertainty | Split-conformal 90% intervals, stratified by method, missing-sensor count and data age, adapted online | Engine view: Calibration |
| Never present inference as observation | Provenance is enforced in code: an Observed value needs a token minted from a healthy reading; every label change is hash-chained | `tests/test_provenance.py`; live violation count (0) |
| Recalibrate when a sensor returns | Probation: its readings must land inside the engine's inferred range before re-admission; each outage ends with a report | Console: outage reports |

The in-app **Checklist** page maps each requirement to a guided story that shows it live; every claim a story makes is
checked by `tests/test_story_and_replay.py`.

## Results (measured, not tuned on the test data)

- **Pre-registered benchmark on the twins** ([`docs/benchmark.md`](docs/benchmark.md); hypotheses committed before the
  first run; 96 fault scenarios + 2.9 h fault-free per run). Run 2, on fresh seeds after fixing what run 1 exposed:
  hard faults caught 51/51 (median 1 s); 0 false alarms in 2.9 h (95% bound 1.3/h); what Understudy shows during a
  fault is about 9x closer to the truth than the faulty sensor's own reading; 0 inferences shown as observations;
  90% intervals cover 87%. Failed: silent faults caught only 27/45, all misses on the pump while the machine itself
  was faulty, where cross-checks pause by design; run 1 caught 44/45 of them but raised 29 false alarms per hour.
  Both runs and the trade-off are reported in full.
- **Real data (SKAB, held-out recordings, 2.9 h):** 1.74 false sensor alarms per hour; injected faults detected:
  disconnect 16/16, stuck 16/16, drift 12/16, noise 14/16. Pressure and voltage cannot be inferred from the other
  sensors, and the Readiness page says so. Full report: `artifacts/skab-pump/readiness.json` and the Readiness page,
  including the history of every change that moved these numbers.
- **Live phone:** calibration recovers the phone's turning axis and camera field of view from 90 s of its own data
  (fake-phone check: axis and sign exact, 84–86° vs true 90°; first real phone: correlation 0.93, 69°). Cover the lens
  and the camera is marked FAILED · blocked within about a second while view motion comes from the gyro, labelled inferred.
- **Flight recorder:** any session (twin, recording or live phone) saves to a tape that replays to the identical
  hash-chained audit log.
- **Ask the engine:** a local model (Qwen3-4B on Ollama), or Google Gemini with a free key when there is no local model,
  answers questions about a session; a validator checks every
  number it states against the engine and that inferred values are called inferred. Latest evaluation (11 fixed
  questions on 3 fault scenarios): 11/11 answers pass the check (10 on the first try), median 17 s per answer, about
  1,900 tokens in and 650 out, on a laptop RTX 3050 6 GB. The same questions through Gemini 3.5 Flash-Lite (free key):
  11/11, all on the first try, median 10 s. All runs, including a failed one, in `artifacts/agent-eval*.json`.

| | |
|---|---|
| ![Glasses: microphones covered; speech inferred from lip motion, no captions](docs/img/glasses-mics.png) | ![Checklist: each SNH-AI-04 requirement, how it is met, and the story that shows it](docs/img/checklist.png) |
| Glasses, mics covered: "probably speaking · can't hear", inferred from lip motion; no words are invented. | Checklist: each SNH-AI-04 requirement, how Understudy meets it, and a story that shows it live. |
| ![Engine view: how one value was produced](docs/img/engine.png) | ![Readiness on real data: what can and cannot be inferred](docs/img/readiness.png) |
| Engine view: every stage that produced a value, with its calibration. | Readiness on held-out SKAB recordings, including what cannot be inferred. |


## Run it

The scripts above do this for you. By hand, with [uv](https://docs.astral.sh/uv/) (or `python -m venv .venv` and
`pip install -e .` instead of `uv sync`):

```bash
uv sync                                   # Python dependencies
uv run uvicorn server.app:app --port 8000 # open http://localhost:8000
```

The repository includes the built console (`web/dist`) and the two twins' trained models. To rebuild them yourself
(Node 20+ for the console; about 3 minutes per model):

```bash
cd web && npm ci && npm run build && cd ..
uv run python -m understudy.train profiles/pump-motor-twin.yaml artifacts/pump-motor-twin
uv run python -m understudy.train profiles/ar-glasses-twin.yaml artifacts/ar-glasses-twin
```

Optional:

```bash
# Real data (SKAB, GPL-3.0; downloaded into the git-ignored data/ folder, never redistributed)
uv run python scripts/get_skab.py && uv run python -W ignore -m understudy.onboard skab

# Your phone over Wi-Fi (phones only share sensors with https pages; this makes a local self-signed certificate)
uv run python scripts/serve_live.py        # or: run.ps1 -Phone  /  ./run.sh --phone
#   then: Your phone -> Pair a phone, scan the QR code, calibrate, go live
#   no phone?  uv run python scripts/fake_phone.py <CODE>   streams twin data as if it were a phone

# Ask the engine, either:
ollama pull qwen3:4b                      # local model; nothing leaves the computer (used whenever Ollama is running)
#   or paste a free Gemini API key (https://aistudio.google.com/apikey) into the Ask panel, or start with
#   GEMINI_API_KEY=... set. Then the question and the session's readings are sent to Google.

uv sync && uv run pytest                   # 92 tests, ~4 min (needs the dev tools)
```

API docs (OpenAPI) at `http://localhost:8000/docs`. Every estimate is JSON with `provenance`, `interval`, `method`,
`observed_from` / `inferred_from`.

## How it works

```
 raw packets ─► fault injector ─► sensor buffers ─► feature plugins ─► health ─► estimation chain ─► provenance ─► UI/API
 (twin, CSV,    (optional, for    (windows per      (per modality:    (rules,    (physics → ML →    (typed tokens,
  phone)         demos & tests)    sensor)           camera, IMU, …)   CUSUM,      history → prior,   hash-chained
                                                                       isolation)  conformal 90%)     audit log)
```

- `understudy/engine.py`: one tick: features, health, isolation, estimates, audit.
- `understudy/health.py`: hard quality rules, CUSUM with hysteresis, probation.
- `understudy/infer/`: estimation chain, conformal calibration, condition model.
- `understudy/provenance.py`: the type rules that make laundering an inference into an observation impossible.
- `understudy/sim/`: the two twins (pump-motor, AR glasses) and the fake phone.
- `understudy/ingest/`: recorded CSV tables and the live phone link.
- `understudy/onboard.py`, `onboard_live.py`: turn recorded data or a phone into a profile, model and readiness report.
- `understudy/agent.py`: Ask-the-engine tools and validator.
- `server/app.py`: FastAPI + WebSocket. `web/`: React + TypeScript console.
- `profiles/*.yaml`: device profiles. Adding a device means writing one, plus a feature plugin if the modality is new.

Design decisions are recorded in [`docs/adr/`](docs/adr/).

## Honesty

- Every screen and API response is labelled SIMULATED, RECORDED, LIVE or REPLAY.
- Twins are grounded in datasheets but not validated against physical devices; the café scene and voice are generated,
  and the glasses' face detector only recognises the twin's own drawn face.
- See [`disclosure/`](disclosure/) for what existed before the event and what was built during it, how AI
  assistance was used, third-party software, datasets and known limits.

## Data

SKAB data is GPL-3.0 and is not included.

Made by Aryan, Sharda University, for SNH'26.
