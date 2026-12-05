"""Story mode: scripted, narrated demo runs.

A story is a YAML file: a machine script, a fixed seed, and timed chapters. Each chapter can inject or clear faults
and tells the UI what to look at. Stories drive the same public fault API a user would, so a story run is recorded
on the flight-recorder tape like any other session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STORY_DIR = Path(__file__).resolve().parent.parent / "stories"


@dataclass
class Chapter:
    at: float
    title: str
    text: str
    focus: str | None = None
    view: str = "console"
    do: list[dict[str, Any]] = field(default_factory=list)
    # Claims the narration makes, checked by tests at the end of the chapter:
    #   provenance: {quantity: OBSERVED|AI_INFERRED|...}   state: {sensor: HEALTHY|FAILED|...}
    #   reason: {sensor: REASON}   readmitted: [sensor]
    expect: dict[str, Any] = field(default_factory=dict)


@dataclass
class Story:
    id: str
    title: str
    device: str
    summary: str
    capabilities: list[int]
    seed: int
    machine: list[dict[str, Any]] | None
    chapters: list[Chapter]

    @property
    def duration(self) -> float:
        return self.chapters[-1].at + 15.0 if self.chapters else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "device": self.device, "summary": self.summary,
                "capabilities": self.capabilities, "duration_s": self.duration, "chapters": len(self.chapters)}


def load_story(path: str | Path) -> Story:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    chapters = [Chapter(at=float(c["at"]), title=str(c["title"]), text=" ".join(str(c["text"]).split()),
                        focus=c.get("focus"), view=str(c.get("view", "console")), do=list(c.get("do", [])),
                        expect=dict(c.get("expect", {})))
                for c in raw["chapters"]]
    if [c.at for c in chapters] != sorted(c.at for c in chapters):
        raise ValueError(f"{path}: chapters must be in time order")
    for c in chapters:
        if c.view not in ("console", "engine"):
            raise ValueError(f"{path}: chapter view must be console or engine")
        for a in c.do:
            if set(a) - {"inject", "clear"}:
                raise ValueError(f"{path}: unknown action {a}")
    return Story(id=str(raw["id"]), title=str(raw["title"]), device=str(raw["device"]),
                 summary=" ".join(str(raw.get("summary", "")).split()), capabilities=list(raw.get("capabilities", [])),
                 seed=int(raw.get("seed", 7)), machine=raw.get("machine"), chapters=chapters)


def all_stories() -> dict[str, Story]:
    out = {}
    for p in sorted(STORY_DIR.glob("*.yaml")):
        s = load_story(p)
        out[s.id] = s
    return out


def check_expect(expect: dict[str, Any], tick: dict[str, Any], readmitted: set[str]) -> list[str]:
    """Return the claims in `expect` that the tick contradicts (empty = narration is true)."""
    bad = []
    est = {e["quantity"]: e for e in tick["estimates"]}
    hl = {h["sensor"]: h for h in tick["health"]}
    for q, p in expect.get("provenance", {}).items():
        if est[q]["provenance"] != p:
            bad.append(f"{q} provenance {est[q]['provenance']} != {p}")
    for s, st in expect.get("state", {}).items():
        allowed = st if isinstance(st, list) else [st]
        if hl[s]["state"] not in allowed:
            bad.append(f"{s} state {hl[s]['state']} not in {allowed}")
    for s, r in expect.get("reason", {}).items():
        if hl[s]["reason"] != r:
            bad.append(f"{s} reason {hl[s]['reason']} != {r}")
    for s in expect.get("readmitted", []):
        if s not in readmitted:
            bad.append(f"{s} not re-admitted")
    for q, m in expect.get("method", {}).items():
        if est[q]["method"] != m:
            bad.append(f"{q} method {est[q]['method']} != {m}")
    if "condition_provenance" in expect and tick["state"]["provenance"] != expect["condition_provenance"]:
        bad.append(f"condition provenance {tick['state']['provenance']} != {expect['condition_provenance']}")
    if "state_set_size_min" in expect and len(tick["state"]["set"]) < expect["state_set_size_min"]:
        bad.append(f"condition set {tick['state']['set']} smaller than {expect['state_set_size_min']}")
    if "state_in_set" in expect and expect["state_in_set"] not in tick["state"]["set"]:
        bad.append(f"{expect['state_in_set']} not in condition set {tick['state']['set']}")
    return bad


def apply_chapter(session: Any, ch: Chapter) -> None:
    for a in ch.do:
        if "inject" in a:
            i = a["inject"]
            session.inject(i["sensor"], i["kind"], float(i.get("duration_s", float("inf"))), float(i.get("severity", 1.0)))
        else:
            session.clear(None if a["clear"] in (None, "all") else a["clear"])


def run_headless(story: Story, profile: Any, bundle: Any, log: Any = None) -> dict[str, Any]:
    """Run a story without a UI, checking every chapter's claims. Used by tests and scripts/run_story.py."""
    from .session import TwinSession  # local import: session imports nothing from here

    s = TwinSession(profile, bundle, seed=story.seed, run_id=f"story-{story.id}", machine=story.machine)
    runner = StoryRunner(story, s.t)
    readmitted: set[str] = set()
    failures: list[str] = []
    last: dict[str, Any] | None = None
    cur: Chapter | None = None
    while True:
        due = runner.advance(s.t)
        if due and cur is not None and last is not None:
            failures += [f"[{cur.title}] {m}" for m in check_expect(cur.expect, last, readmitted)]
        for ch in due:
            apply_chapter(s, ch)
            cur = ch
            if log:
                log(f"{s.t - runner.t0:6.2f}s  ▶ {ch.title}")
        last = s.step()
        for ev in last["events"]:
            if ev["type"] == "readmitted":
                readmitted.add(ev["sensor"])
            if log and ev["type"] in ("state_change", "readmitted", "readmission_rejected"):
                log(f"{s.t - runner.t0:6.2f}s    {ev['type']} {ev.get('sensor')} {ev.get('frm', '')}→{ev.get('to', '')} "
                    f"{ev.get('reason') or ''}")
        if s.t - runner.t0 >= story.duration:
            break
    if cur is not None and last is not None:
        failures += [f"[{cur.title}] {m}" for m in check_expect(cur.expect, last, readmitted)]
    return {"failures": failures, "readmitted": sorted(readmitted), "tape": s.tape(), "final": last}


class StoryRunner:
    """Walks a story along session time. `advance(t)` returns chapters that just became due (apply their actions)."""

    def __init__(self, story: Story, t0: float, hold: bool = False) -> None:
        self.story = story
        self.t0 = t0
        self.index = -1
        # hold: when the next chapter is due, wait for next() instead of moving on. The caller stops the session
        # clock while waiting, so the story unfolds exactly as in auto mode, only with breaks between chapters.
        self.hold = hold

    def ready(self, t: float) -> bool:
        """Waiting for the viewer: the next chapter is due but has not been started."""
        i = self.index + 1
        return self.hold and self.index >= 0 and i < len(self.story.chapters) and t - self.t0 >= self.story.chapters[i].at

    def advance(self, t: float) -> list[Chapter]:
        due = []
        while self.index + 1 < len(self.story.chapters) and t - self.t0 >= self.story.chapters[self.index + 1].at:
            if self.hold and self.index >= 0:
                break
            self.index += 1
            due.append(self.story.chapters[self.index])
        return due

    def next(self, t: float) -> Chapter | None:
        """Start the next chapter, if it is due."""
        if not self.ready(t):
            return None
        self.index += 1
        return self.story.chapters[self.index]

    def state(self, t: float) -> dict[str, Any]:
        s = self.story
        ch = s.chapters[self.index] if self.index >= 0 else None
        nxt = s.chapters[self.index + 1].at if self.index + 1 < len(s.chapters) else None
        return {"id": s.id, "title": s.title, "index": self.index, "count": len(s.chapters),
                "elapsed": round(t - self.t0, 2), "next_at": nxt, "done": t - self.t0 >= s.duration,
                "hold": self.hold, "ready": self.ready(t),
                "chapter": None if ch is None else {"title": ch.title, "text": ch.text, "focus": ch.focus,
                                                    "view": ch.view}}
