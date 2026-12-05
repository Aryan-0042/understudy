"""Per-sensor ring buffers that turn a packet stream into analysis windows."""

from __future__ import annotations

from collections import deque

import numpy as np

from .contracts import Packet
from .features import Window
from .profiles import SensorSpec


class SensorBuffer:
    def __init__(self, spec: SensorSpec, keep_s: float | None = None) -> None:
        self.spec = spec
        self.keep_s = keep_s if keep_s is not None else max(spec.window_s * 2, 4.0)
        self.packets: deque[Packet] = deque()
        self.last_arrival: float = -1e9     # t_end of the newest packet received
        self.last_data: float = -1e9        # t_end of the newest packet that carried data

    def push(self, p: Packet) -> None:
        self.packets.append(p)
        self.last_arrival = max(self.last_arrival, p.t_end)
        has_data = len(p.data) > 0 if p.data.ndim else False
        if self.spec.modality == "pulse":
            has_data = True                 # an empty pulse packet still proves the link is alive
        if has_data:
            self.last_data = max(self.last_data, p.t_end)
        while self.packets and self.packets[0].t_end < self.last_arrival - self.keep_s:
            self.packets.popleft()

    def window(self, t_end: float) -> Window:
        t0 = t_end - self.spec.window_s
        s = self.spec
        ps = [p for p in self.packets if p.t_end > t0 and p.t0 < t_end]
        if s.modality == "pulse":
            times = np.concatenate([p.data for p in ps]) if ps else np.zeros(0)
            times = times[(times >= t0) & (times < t_end)]
            return Window(s.id, t0, t_end, 0.0, times, times)
        if s.modality in ("thermal_image", "camera"):
            if not ps:
                return Window(s.id, t0, t_end, 0.0, np.zeros(0), np.zeros(0), np.zeros((0, 1, 1)))
            fr = np.concatenate([p.data for p in ps if len(p.data)]) if any(len(p.data) for p in ps) else np.zeros((0, 1, 1))
            tt = np.concatenate([p.times for p in ps if p.times is not None and len(p.times)]) if len(fr) else np.zeros(0)
            m = (tt >= t0) & (tt < t_end)
            return Window(s.id, t0, t_end, 0.0, np.zeros(0), tt[m], fr[m])
        if s.rate_hz <= 0:   # irregular scalar samples with timestamps
            if not ps:
                return Window(s.id, t0, t_end, 0.0, np.zeros(0), np.zeros(0))
            v = np.concatenate([p.data for p in ps])
            tt = np.concatenate([p.times for p in ps])
            m = (tt >= t0) & (tt < t_end)
            return Window(s.id, t0, t_end, 0.0, v[m], tt[m])
        # regularly sampled signal: stitch packets, keep samples inside the window
        if not ps:
            return Window(s.id, t0, t_end, s.rate_hz, np.zeros(0), None)
        chunks = []
        for p in ps:
            n = len(p.data)
            if n == 0:
                continue
            i0 = max(0, int(round((t0 - p.t0) * p.rate)))
            i1 = min(n, int(round((t_end - p.t0) * p.rate)))
            if i1 > i0:
                chunks.append(p.data[i0:i1])
        x = np.concatenate(chunks) if chunks else np.zeros(0)
        return Window(s.id, t0, t_end, s.rate_hz, x, None)

    def age(self, t: float) -> float:
        """Seconds since this sensor last delivered data."""
        return t - self.last_data
