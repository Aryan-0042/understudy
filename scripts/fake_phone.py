"""Stream a fake phone into a pairing code, in real time, over the same WebSocket the phone page uses.

The data is the AR-glasses twin re-encoded as phone packets (understudy/sim/phone_feed.py), with yaw on a hidden phone
axis, so calibration has something to discover. For demos and tests without a phone; the UI labels the session LIVE
because the server cannot tell, so say so when you use it.

    uv run python scripts/fake_phone.py <CODE> [--seconds 300] [--cover-at 60] [--webcam] [--mute-at 90]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def shift(msg: bytes, ms: float) -> bytes:
    """Move a wire message's timestamp by ms."""
    (hl,) = struct.unpack_from("<I", msg, 0)
    h = json.loads(msg[4:4 + hl])
    h["t"] += ms
    hb = json.dumps(h).encode()
    return struct.pack("<I", len(hb)) + hb + msg[4 + hl:]


async def main() -> None:
    import websockets

    from understudy.sim.phone_feed import twin_messages
    ap = argparse.ArgumentParser()
    ap.add_argument("code")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--cover-at", type=float, default=None, help="cover the lens from this second on")
    ap.add_argument("--url", default="ws://localhost:8000")
    ap.add_argument("--webcam", action="store_true", help="act as the webcam device (face tracker, no gyro)")
    ap.add_argument("--mute-at", type=float, default=None, help="mute the microphone from this second on")
    a = ap.parse_args()
    async with websockets.connect(f"{a.url}/v1/live/links/{a.code.upper()}/ingest", max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "ua": "fake phone (AR-glasses twin data)", "motion": "yes",
                                  "camera": "yes", "mic": "yes"}))
        async def drain() -> None:
            # The server pushes a status message every second; read them, or the socket stops answering pings.
            async for _ in ws:
                pass

        reader = asyncio.create_task(drain())
        t0 = time.perf_counter()
        n = 0
        stall_ms = 0.0
        for t, msgs in twin_messages(a.seconds, covered_from=a.cover_at, webcam=a.webcam, muted_from=a.mute_at):
            # Like a real phone: its clock is wall time. If this process fell behind (CPU busy), the phone "stalled":
            # leave a gap and carry on from now, rather than sending the backlog faster than real time.
            lag = time.perf_counter() - (t0 + t)
            if lag > 0.5:
                stall_ms += lag * 1000
                t0 += lag
            for m in msgs:
                await ws.send(shift(m, stall_ms) if stall_ms else m)
                n += 1
            await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
            if int(t * 4) % 40 == 0:
                print(f"  t={t:6.1f} s  {n} packets sent", flush=True)
        reader.cancel()


if __name__ == "__main__":
    asyncio.run(main())
