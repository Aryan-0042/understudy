# Understudy in one container: builds the web console, uses the shipped twin models (trains them only if missing),
# serves on port 8000. SKAB (GPL-3.0) is not included; run scripts/get_skab.py + onboarding locally for real data.
#
#   docker build -t understudy .
#   docker run --rm -p 8000:8000 understudy          -> http://localhost:8000
#
# Ask the engine needs Ollama on the host:   docker run --rm -p 8000:8000 -e UNDERSTUDY_OLLAMA=http://host.docker.internal:11434 understudy

FROM node:20-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY understudy/ understudy/
COPY server/ server/
COPY profiles/ profiles/
COPY stories/ stories/
COPY scripts/ scripts/
COPY artifacts/ artifacts/
RUN uv sync --frozen --no-dev
# The two twin models ship with the repository; they are trained here only if missing (fixed seeds, about 5 minutes).
RUN for d in pump-motor-twin ar-glasses-twin; do \
      [ -f artifacts/$d/bundle.pkl ] || uv run --no-dev python -W ignore -m understudy.train profiles/$d.yaml artifacts/$d; \
    done
COPY --from=web /web/dist web/dist
# Run as an ordinary user (uid 1000, as hosts such as Hugging Face Spaces expect); it writes only phone
# calibrations (artifacts/) and live recordings (data/).
RUN useradd -m -u 1000 user && mkdir -p data && chown -R user artifacts data
USER user
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
