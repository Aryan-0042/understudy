"""Recorded tabular sensor data (CSV) as a data source.

A `Table` is one recording session: timestamps, one array per sensor column, one label per row. `TableSource`
plays tables as sensor packets on the same interface as the digital twin (`t`, `step(dt)`, `truth()`), so the engine,
fault injector, stories and flight recorder work unchanged on real data.
"""

from __future__ import annotations

import csv
import datetime as _dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import Packet


@dataclass
class Table:
    name: str                       # e.g. "valve1/3"
    t: np.ndarray                   # seconds from the session start, increasing
    cols: dict[str, np.ndarray]     # column name -> values (NaN where missing)
    labels: np.ndarray              # one state label per row

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) else 0.0


def read_csv_table(path: str | Path, name: str, *, time_col: str, delimiter: str = ",",
                   label_col: str | None = None, label_map: dict[str, str] | None = None,
                   default_label: str = "NORMAL", drop: tuple[str, ...] = ()) -> Table:
    """Read a CSV with a timestamp column (ISO datetime or seconds) and numeric sensor columns."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter=delimiter))
    head, body = rows[0], [r for r in rows[1:] if r]
    ti = head.index(time_col)
    li = head.index(label_col) if label_col and label_col in head else None
    skip = {time_col, *(drop or ()), *([label_col] if label_col else [])}
    names = [h for h in head if h not in skip]
    idx = [head.index(h) for h in names]

    def ts(x: str) -> float:
        try:
            return float(x)
        except ValueError:
            return _dt.datetime.fromisoformat(x).timestamp()

    def num(x: str) -> float:
        try:
            v = float(x)
            return v if math.isfinite(v) else math.nan
        except ValueError:
            return math.nan

    t = np.asarray([ts(r[ti]) for r in body], dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t = t[order] - t[order][0]
    data = np.asarray([[num(r[i]) for i in idx] for r in body], dtype=np.float64)[order]
    if li is not None:
        raw = [str(r[li]).strip() for r in body]
        lm = label_map or {}
        labels = np.asarray([lm.get(x, lm.get(str(num(x)), x)) for x in raw])[order]
    else:
        labels = np.full(len(t), default_label)
    return Table(name, t, {n: data[:, j] for j, n in enumerate(names)}, labels)


# ---- SKAB (Skoltech Anomaly Benchmark, GPL-3.0; fetched by scripts/get_skab.py, never bundled) ----------------
SKAB_COLUMNS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature", "Thermocouple",
                "Voltage", "Volume Flow RateRMS"]
SKAB_LABELS = {"0": "NORMAL", "0.0": "NORMAL", "1": "ANOMALY", "1.0": "ANOMALY"}


SKAB_DIR = Path(__file__).resolve().parents[2] / "data" / "skab" / "data"   # not the working directory's data/


def skab_sessions(root: str | Path = SKAB_DIR) -> list[Table]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found. Run: uv run python scripts/get_skab.py")
    out = []
    files = [root / "anomaly-free" / "anomaly-free.csv"]
    for group in ("valve1", "valve2", "other"):
        files += sorted((root / group).glob("*.csv"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    for f in files:
        name = f"{f.parent.name}/{f.stem}"
        out.append(read_csv_table(f, name, time_col="datetime", delimiter=";", label_col="anomaly",
                                  label_map=SKAB_LABELS, drop=("changepoint",)))
    return out


class TableSource:
    """Plays one or more tables back to back as scalar sensor packets (gaps between tables are closed)."""

    def __init__(self, tables: list[Table], sensor_cols: dict[str, str], loop: bool = True, gap_s: float = 1.0) -> None:
        if not tables:
            raise ValueError("No tables to play")
        self.tables = tables
        self.sensor_cols = sensor_cols
        self.loop = loop
        self.t = 0.0
        # Global timeline: table k starts where table k-1 ended (+gap)
        self._starts: list[float] = []
        s = 0.0
        for tb in tables:
            self._starts.append(s)
            s += tb.duration + gap_s
        self.period = s
        self.k = 0      # current table
        self.i = 0      # next row of the current table

    def _row_time(self, k: int, i: int, lap: int) -> float:
        return lap * self.period + self._starts[k] + float(self.tables[k].t[i] - self.tables[k].t[0])

    def step(self, dt: float) -> list[Packet]:
        t_end = self.t + dt
        buf: dict[str, tuple[list[float], list[float]]] = {s: ([], []) for s in self.sensor_cols}
        lap = int(self.t // self.period) if self.loop else 0
        while True:
            tb = self.tables[self.k]
            if self.i >= len(tb.t):
                self.k, self.i = self.k + 1, 0
                if self.k >= len(self.tables):
                    if not self.loop:
                        self.k = len(self.tables) - 1
                        self.i = len(tb.t)
                        break
                    self.k, lap = 0, lap + 1
                continue
            tr = self._row_time(self.k, self.i, lap)
            if tr >= t_end:
                break
            if tr >= self.t:
                for s, c in self.sensor_cols.items():
                    v = tb.cols[c][self.i]
                    if math.isfinite(v):
                        buf[s][0].append(v)
                        buf[s][1].append(tr)
            self.i += 1
        self.t = t_end
        out = []
        for s, (vals, times) in buf.items():
            out.append(Packet(s, times[0] if times else self.t - dt, 0.0, np.asarray(vals, dtype=np.float64),
                              np.asarray(times, dtype=np.float64)))
        return out

    def truth(self) -> dict[str, Any]:
        tb = self.tables[min(self.k, len(self.tables) - 1)]
        i = max(0, min(self.i - 1, len(tb.labels) - 1))
        return {"state": str(tb.labels[i]), "session": tb.name}
