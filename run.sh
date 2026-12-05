#!/usr/bin/env bash
# Understudy: set up and start with one command (macOS / Linux).
#
#     ./run.sh                 (or: bash run.sh)
#     PORT=8080 ./run.sh       another port
#     ./run.sh --phone         also serve https on the local network (port 8443), to use your phone as a live sensor
#
# Needs Python 3.11 or newer. Uses uv if it is installed, otherwise a plain virtual environment with pip.
# The web console and the two simulated devices' models come prebuilt, so no Node.js and no training wait.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8000}"
PHONE=0
[ "${1:-}" = "--phone" ] && PHONE=1
PY=.venv/bin/python
step() { printf '\n== %s\n' "$1"; }
fail() { printf '\n%s\n' "$1" >&2; exit 1; }

# ---- 1. Python environment ---------------------------------------------------------------------------------
step "Python environment"
if command -v uv >/dev/null 2>&1; then
  echo "  using uv"
  uv sync --no-dev
else
  # a half-made .venv (e.g. from a failed first run) is rebuilt
  if [ -d .venv ] && ! "$PY" -m pip --version >/dev/null 2>&1; then rm -rf .venv; fi
  if [ ! -x "$PY" ]; then
    BASE=""
    for c in python3.13 python3.12 python3.11 python3 python; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        BASE="$c"; break
      fi
    done
    [ -n "$BASE" ] || fail "Python 3.11 or newer is needed: https://www.python.org/downloads/ (or install uv: https://docs.astral.sh/uv/)"
    echo "  creating .venv with $BASE"
    if ! "$BASE" -m venv .venv; then
      rm -rf .venv
      fail "Could not create a virtual environment (see above). Either install the package it names
(Debian/Ubuntu: sudo apt-get install python3-venv), or install uv, which needs nothing else:
    curl -LsSf https://astral.sh/uv/install.sh | sh
then run ./run.sh again."
    fi
  fi
  echo "  installing dependencies with pip (first time: about a minute)"
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -e .
fi
if ! "$PY" -c "import lightgbm" 2>/dev/null; then
  if [ "$(uname)" = "Darwin" ]; then
    fail "LightGBM needs OpenMP on macOS. Run:  brew install libomp   and then ./run.sh again."
  fi
  fail "LightGBM could not load. On Debian/Ubuntu run:  sudo apt-get install libgomp1   and then ./run.sh again."
fi

# ---- 2. Models ------------------------------------------------------------------------------------------------
step "Models"
pids=()
for d in pump-motor-twin ar-glasses-twin; do
  if [ -f "artifacts/$d/bundle.pkl" ]; then echo "  $d: ready"; continue; fi
  echo "  $d: training (about 3 minutes, log in artifacts/$d.train.log)"
  "$PY" -W ignore -m understudy.train "profiles/$d.yaml" "artifacts/$d" > "artifacts/$d.train.log" 2>&1 &
  pids+=($!)
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || fail "Training failed; see the logs in artifacts/."; done

# ---- 3. Web console -------------------------------------------------------------------------------------------
step "Web console"
if [ -f web/dist/index.html ]; then
  echo "  prebuilt console found"
elif command -v npm >/dev/null 2>&1; then
  (cd web && npm ci && npm run build) || fail "Building the console failed (see above)."
else
  fail "web/dist is missing and Node.js is not installed. Use the repository as cloned (it includes web/dist), or install Node 20+."
fi

# ---- 4. Start -------------------------------------------------------------------------------------------------
if "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', $PORT)) != 0)" 2>/dev/null; then
  fail "Port $PORT is in use. Pick another:  PORT=8080 ./run.sh"
fi
URL="http://localhost:$PORT"
step "Starting Understudy on $URL  (Ctrl+C to stop)"
cat <<EOF
  Optional extras (not needed for the demo):
    - Real recordings (SKAB):     $PY scripts/get_skab.py && $PY -m understudy.onboard skab
    - Ask the engine (AI):        paste a free Gemini key in the Ask panel (aistudio.google.com/apikey),
                                  or for a local model: install Ollama (https://ollama.com), then: ollama pull qwen3:4b
    - Your phone as a sensor:     stop this, then: ./run.sh --phone
EOF
if [ "$PHONE" = 1 ]; then
  echo '  Phone mode: in the console open "Your phone, live", press Pair a phone and scan the QR code (same Wi-Fi).'
fi
(
  for _ in $(seq 1 90); do
    if "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/healthz', timeout=5)" 2>/dev/null; then
      if command -v open >/dev/null 2>&1; then open "$URL"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1; fi
      break
    fi
    sleep 1
  done
) &
if [ "$PHONE" = 1 ]; then
  # http on this computer as usual, plus https on the local network for the phone (self-signed certificate)
  PORT="$PORT" exec "$PY" scripts/serve_live.py
fi
exec "$PY" -m uvicorn server.app:app --host 127.0.0.1 --port "$PORT"
