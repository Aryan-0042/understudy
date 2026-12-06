"""Record the data for the browser preview (GitHub Pages): the guided stories played by the real engine, tick by tick,
plus the read-only pages' data. Nothing in the preview is computed in the browser; it replays these recordings.

    uv run uvicorn server.app:app --port 8000          # in another terminal
    uv run python scripts/record_preview.py http://127.0.0.1:8000

Writes web/preview-data/ (the Pages workflow copies it into the preview build).
"""
from __future__ import annotations

import asyncio
import gzip
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "preview-data"
TWINS = ("pump-motor-twin", "ar-glasses-twin")      # stories run on the twins; SKAB data stays local (GPL-3.0)


def call(base: str, path: str, body: dict | None = None, method: str | None = None) -> object:
    req = urllib.request.Request(base + path, method=method or ("POST" if body is not None else "GET"),
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def save(rel: str, obj: object) -> None:
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def thin_views(ticks: list[dict]) -> None:
    """Camera frames are most of a glasses tick: keep every second one at half size. A tick without a 'view' key
    reuses the last frame in the preview; a covered camera (view None) is kept as it is."""
    import base64

    import numpy as np
    for i, t in enumerate(ticks):
        v = t.get("view")
        if not isinstance(v, dict):
            continue
        if i % 2:
            del t["view"]
            continue
        w, h = v["w"], v["h"]
        g = np.frombuffer(base64.b64decode(v["gray_b64"]), np.uint8).reshape(h, w)
        g = g[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
        t["view"] = {**v, "w": w // 2, "h": h // 2, "gray_b64": base64.b64encode(g.tobytes()).decode()}


async def record_story(base: str, story: dict) -> tuple[str, int]:
    s = call(base, "/v1/sessions", {"device": story["device"], "story": story["id"]})
    sid = s["session_id"]
    call(base, f"/v1/sessions/{sid}/story", {"action": "hold", "hold": False})      # play straight through
    ticks: list[dict] = []
    ws_url = base.replace("http", "ws", 1) + f"/v1/sessions/{sid}/stream"
    done_at = None
    async with websockets.connect(ws_url, max_size=None) as ws:
        while True:
            t = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            if t.get("type") == "error":
                raise RuntimeError(f"{story['id']}: {t.get('message')}")
            if ticks and t["t"] <= ticks[-1]["t"]:
                continue
            ticks.append(t)
            st = t.get("story") or {}
            if st.get("done") and done_at is None:
                done_at = t["t"]
            if done_at is not None and t["t"] - done_at >= 4:        # a few seconds past the last chapter
                break
    call(base, f"/v1/sessions/{sid}", method="DELETE")
    thin_views(ticks)
    s["session_id"] = story["id"]
    save(f"sessions/{story['id']}.json", s)
    raw = json.dumps(ticks, separators=(",", ":")).encode()
    (OUT / "ticks").mkdir(parents=True, exist_ok=True)
    (OUT / "ticks" / f"{story['id']}.json.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    return story["id"], len(ticks)


async def main(base: str) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    devices = call(base, "/v1/devices")
    save("devices.json", devices)
    for d in devices:
        try:
            save(f"readiness/{d['id']}.json", call(base, f"/v1/devices/{d['id']}/readiness"))
        except Exception:      # a device without a readiness report (a phone not yet calibrated here)
            pass
    save("evaluation.json", call(base, "/v1/evaluation"))
    stories = [s for s in call(base, "/v1/stories") if s["device"] in TWINS]
    save("stories.json", stories)
    for sid, n in await asyncio.gather(*(record_story(base, s) for s in stories)):
        print(f"{sid}: {n} ticks")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
