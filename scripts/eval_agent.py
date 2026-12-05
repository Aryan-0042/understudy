"""Evaluate Ask-the-engine with the local model: fixed questions on fixed fault scenarios, scored by the validator.

For each scenario a session runs headless (seeded, same every time) until a fault has been handled, then every
question is asked once. Reported per answer: did the first draft pass the validator, did the final answer pass, how
many numbers were checked, tool calls, model calls, tokens (Ollama's counts; output includes the model's thinking) and
seconds from question to checked answer. Also recorded: the engine's own time per tick in each scenario, and the GPU and
memory the model ran on. Nothing is tuned on these results; they are written as measured.

    uv run python scripts/eval_agent.py "what changed since the last run"   ->  artifacts/agent-eval.json
    UNDERSTUDY_LLM=gemini GEMINI_API_KEY=... uv run python scripts/eval_agent.py   ->  artifacts/agent-eval-gemini.json
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCENARIOS = [
    {"device": "pump-motor-twin", "inject": [(8, "tacho", "dropout")], "steps": 60,
     "questions": ["Which sensors are failing, and why?", "Is the shaft speed measured or inferred right now?",
                   "What is the shaft speed?", "What happened in the last minute?"]},
    {"device": "ar-glasses-twin", "inject": [(8, "mics", "occlusion")], "steps": 70,
     "questions": ["Is someone speaking, and how do you know?", "Which sensors can I trust right now?",
                   "What is the sound level?", "What happened in the last minute?"]},
    {"device": "ar-glasses-twin", "inject": [(8, "cam", "occlusion")], "steps": 60,
     "questions": ["Is the camera working?", "How fast is the view moving, and where does that number come from?",
                   "Is the partner in view?"]},
]


HISTORY_KEYS = ("run", "date", "answers", "first_draft_pass", "final_pass", "median_seconds", "change")


def run_scenario(sc: dict) -> tuple[object, object]:
    from server.app import clean
    from understudy.agent import Snapshot
    from understudy.profiles import load_profile
    from understudy.session import TwinSession
    from understudy.train import Bundle
    prof = load_profile(ROOT / "profiles" / f"{sc['device']}.yaml")
    b = Bundle.load(ROOT / "artifacts" / sc["device"])
    s = TwinSession(prof, b, seed=11, run_id="eval")
    hist, tick, tick_ms = [], None, []
    todo = {step: (sensor, kind) for step, sensor, kind in sc["inject"]}
    for i in range(sc["steps"]):
        if i in todo:
            s.inject(*todo[i])
        t0 = time.perf_counter()
        raw = s.step()
        tick_ms.append((time.perf_counter() - t0) * 1000)
        tick = clean(raw)
        hist.append({"t": tick["t"], "estimates": {e["quantity"]: [e["value"], *e["interval"], e["provenance"]]
                                                   for e in tick["estimates"]}})
    snap = Snapshot(tick, hist, clean(list(s.engine.events)), clean(list(s.engine.reports)), prof.to_dict())
    return snap, tick, tick_ms


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def cpu() -> str | None:
    import platform
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            return out or platform.processor() or None
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine() or None


def hardware() -> dict:
    """GPU (nvidia-smi, if present) and how much of the model Ollama holds in GPU memory."""
    hw: dict = {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if out:
            name, mem, drv = [x.strip() for x in out.splitlines()[0].split(",")]
            hw["gpu"], hw["gpu_memory_total"], hw["driver"] = name, mem, drv
    except (OSError, subprocess.SubprocessError, ValueError):
        hw["gpu"] = None
    try:
        from understudy.agent import OLLAMA
        with urllib.request.urlopen(f"{OLLAMA}/api/ps", timeout=5) as r:
            for m in json.loads(r.read()).get("models", []):
                hw["ollama_model"] = m.get("name")
                hw["model_memory_gb"] = round(m.get("size", 0) / 1e9, 2)
                hw["model_in_gpu_memory_gb"] = round(m.get("size_vram", 0) / 1e9, 2)
                hw["context_length"] = m.get("context_length")
    except (OSError, ValueError):
        pass
    return hw


def main() -> None:
    from understudy import agent
    st = agent.status()
    if not st["available"]:
        sys.exit(f"Model not available: {st}")
    rows, scenarios = [], []
    for sc in SCENARIOS:
        snap, tick, tick_ms = run_scenario(sc)
        faults = ", ".join(f"{x[1]} {x[2]}" for x in sc["inject"])
        print(f"== {sc['device']} · {faults} · t={tick['t']}")
        for q in sc["questions"]:
            first: dict = {}
            orig = agent.check_answer

            def spy(text: str, facts: list, _o=orig, _f=first) -> dict:
                res = _o(text, facts)
                _f.setdefault("check", res)
                return res
            agent.check_answer = spy
            try:
                a = agent.ask(q, snap)
            finally:
                agent.check_answer = orig
            checked = sum(1 for n in a.check["numbers"] if n["source"])
            rows.append({"device": sc["device"], "faults": faults, "question": q, "answer": a.answer,
                         "first_draft_ok": first["check"]["ok"], "final_ok": a.check["ok"], "retried": a.retried,
                         "numbers_checked": checked, "problems": [n for n in a.check["numbers"] if not n["ok"]],
                         "tool_calls": [c["tool"] for c in a.calls], "seconds": round(a.seconds, 1),
                         "model_calls": a.usage.get("model_calls", 0), "prompt_tokens": a.usage.get("prompt_tokens", 0),
                         "output_tokens": a.usage.get("output_tokens", 0),
                         "model_seconds": round(a.usage.get("model_seconds", 0.0), 1),
                         "load_seconds": round(a.usage.get("load_seconds", 0.0), 1),
                         "generate_seconds": round(a.usage.get("generate_seconds", 0.0), 2)})
            u = rows[-1]
            print(f"   [{'ok ' if a.check['ok'] else 'BAD'}{' (retried)' if a.retried else ''}] {a.seconds:5.1f}s  "
                  f"{u['model_calls']} calls, {u['prompt_tokens']} in / {u['output_tokens']} out tokens  {q}")
            print("      " + a.answer.replace("\n", " ")[:300])
        mine = [r for r in rows if r["device"] == sc["device"] and r["faults"] == faults]
        scenarios.append({
            "device": sc["device"], "faults": faults, "questions": len(mine),
            "engine_tick_ms_median": round(statistics.median(tick_ms), 2), "engine_tick_ms_p95": round(pct(tick_ms, 0.95), 2),
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in mine),
            "output_tokens_total": sum(r["output_tokens"] for r in mine),
            "prompt_tokens_per_answer_median": statistics.median(r["prompt_tokens"] for r in mine),
            "output_tokens_per_answer_median": statistics.median(r["output_tokens"] for r in mine),
            "seconds_per_answer_median": statistics.median(r["seconds"] for r in mine),
            "seconds_per_answer_max": max(r["seconds"] for r in mine)})
    n = len(rows)
    summary = {"model": st["model"], "provider": st["provider"], "answers": n,
               "first_draft_pass": sum(r["first_draft_ok"] for r in rows), "final_pass": sum(r["final_ok"] for r in rows),
               "empty_answers": sum(not r["answer"].strip() for r in rows),
               "median_seconds": statistics.median(r["seconds"] for r in rows),
               "p90_seconds": pct([r["seconds"] for r in rows], 0.9),
               "max_seconds": max(r["seconds"] for r in rows),
               "model_calls_per_answer_median": statistics.median(r["model_calls"] for r in rows),
               "prompt_tokens_per_answer_median": statistics.median(r["prompt_tokens"] for r in rows),
               "output_tokens_per_answer_median": statistics.median(r["output_tokens"] for r in rows),
               # local model: generation speed on this GPU; Gemini runs on Google's servers, so neither applies
               "output_tokens_per_second": round(sum(r["output_tokens"] for r in rows)
                                                 / max(1e-9, sum(r["generate_seconds"] for r in rows)), 1)
                                           if st["provider"] == "ollama" else None,
               "hardware": hardware() if st["provider"] == "ollama"
                           else {"model_runs_on": "Google's servers (Gemini API, free tier)"},
               "date": time.strftime("%Y-%m-%d"),
               "note": "Scored by the validator in understudy/agent.py (numbers must match tool results; inferred values "
                       "must be called inferred). The validator does not judge whether the explanation is correct. "
                       "engine_tick_ms: wall time of one 0.25 s tick, including the twin simulating that tick's raw "
                       "sensor data (camera frames, audio), so the engine alone is faster.",
               "cpu": cpu()}
    # the local model's results feed the About page; Gemini's are kept apart
    out = ROOT / "artifacts" / ("agent-eval.json" if st["provider"] == "ollama" else f"agent-eval-{st['provider']}.json")
    # earlier runs stay on record (summary only), newest last
    history, run = [], 1
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        history = old.get("history", []) + [{k: old["summary"].get(k) for k in HISTORY_KEYS}]
        run = (old["summary"].get("run") or len(history)) + 1
    summary["run"] = run
    summary["change"] = sys.argv[1] if len(sys.argv) > 1 else ""
    out.write_text(json.dumps({"summary": summary, "history": history, "scenarios": scenarios, "answers": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
