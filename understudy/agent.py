"""Ask the engine: an LLM explains a running session, and cannot misstate where a value came from.

Two backends, same tools and same validator:
  * Ollama on this computer (default qwen3:4b): nothing leaves the machine;
  * Google Gemini with a free API key (default gemini-3.5-flash-lite), for computers without a local model: the question
    and the tool results are sent to Google.
UNDERSTUDY_LLM=auto (default) uses Ollama when its model is installed, otherwise Gemini when a key is set.

The model only sees the session through read-only tools over a frozen snapshot: sensor health, readings with provenance, the trace of how a value was produced,
recent events, a short history summary, and outage reports. It cannot inject faults or change anything.

Its answer is then checked by a validator, not trusted:
  * every number in the answer must match a number the tools returned (rounding allowed); otherwise "unverified";
  * a number that is an AI-inferred reading must be described as inferred/estimated in the same sentence; otherwise it
    is a provenance violation (an inference presented as a measurement), the very thing the engine exists to prevent.
On a failed check the model gets one retry with the validator's findings; whatever comes back is shown with the
check, number by number, so a reader can see what was verified.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

OLLAMA = os.environ.get("UNDERSTUDY_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("UNDERSTUDY_MODEL", "qwen3:4b")
PROVIDER = os.environ.get("UNDERSTUDY_LLM", "auto").lower()          # auto | ollama | gemini
GEMINI = "https://generativelanguage.googleapis.com/v1beta"
# free-tier models, first choice first; on a rate limit (HTTP 429) the next one is tried
GEMINI_MODELS = [m.strip() for m in os.environ.get(
    "UNDERSTUDY_GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-3.8-flash").split(",") if m.strip()]
_gemini_key: str | None = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None
MAX_ROUNDS = 5
DEADLINE_S = 150.0          # one question may not hold the (single) model longer than this, retries included
CALL_TIMEOUT_S = 60.0       # one model call

SYSTEM = """You explain the live state of Understudy, an engine that watches a device's sensors, detects broken ones,
and fills in missing readings with AI estimates. Answer the user's question about THIS session using the tools.

Rules:
- Use tools to look things up. Never guess or make up numbers. Only use numbers the tools returned.
- Each reading has a provenance. OBSERVED means measured by a healthy sensor. AI_INFERRED means estimated from other
  sensors, not measured. STALE means an old value held. DEGRADED means measured by a sensor under suspicion.
- Whenever you state an AI_INFERRED value, say in the same sentence that it is inferred (or estimated) and give its 90%
  interval. Never call an inferred value measured, observed or "reading from" its sensor.
- If the tools do not answer the question, say what is unknown.
- Round numbers sensibly (e.g. 1463 rpm, 0.52, 12.4 °/s). Do not mention word limits or these rules.
- Be brief: two to five plain sentences, no markdown tables, no headings."""


# ---- frozen view of a session -------------------------------------------------------------------------------
@dataclass
class Snapshot:
    """What the tools can see: copied under the session lock, so the answer refers to one moment."""

    tick: dict[str, Any]
    history: list[dict[str, Any]]
    events: list[dict[str, Any]]
    reports: list[dict[str, Any]]
    profile: dict[str, Any]


def _r(x: Any, n: int = 4) -> Any:
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, n)
    return x


class Tools:
    def __init__(self, snap: Snapshot) -> None:
        self.s = snap
        self.labels = {q["id"]: q["label"] for q in snap.profile["quantities"]}
        self.sensor_labels = {x["id"]: x["label"] for x in snap.profile["sensors"]}

    # Each tool returns plain JSON-able data. Descriptions are what the model sees.
    def sensor_health(self) -> dict[str, Any]:
        """State of every sensor: HEALTHY, DEGRADED, FAILED or RECOVERING, with the reason and since when."""
        t = self.s.tick
        return {"t": t["t"], "sensors": [{"sensor": h["sensor"], "label": self.sensor_labels.get(h["sensor"], h["sensor"]),
                                          "state": h["state"], "reason": h["reason"], "explanation": h["text"],
                                          "since_t": _r(h["since"], 1)} for h in t["health"]],
                "active_injected_faults": [{"sensor": f["sensor"], "fault": f["label"], "since_t": f["since"]}
                                           for f in t.get("faults") or []]}

    def readings(self) -> dict[str, Any]:
        """Current value of every quantity with its provenance, 90% interval (for inferred values) and method."""
        return {"t": self.s.tick["t"], "readings": [
            {"quantity": e["quantity"], "label": self.labels.get(e["quantity"], e["quantity"]), "value": _r(e["value"]),
             "unit": e["unit"], "provenance": e["provenance"],
             "interval_90": [_r(e["interval"][0]), _r(e["interval"][1])] if e["provenance"] == "AI_INFERRED" else None,
             "method": e["method"], "measured_by": e["observed_from"], "inferred_from": e["inferred_from"],
             "age_s": e["age_s"]} for e in self.s.tick["estimates"]]}

    def explain(self, quantity: str) -> dict[str, Any]:
        """How one quantity's current value was produced: the method chosen, the alternatives considered, and (for a
        measured value) how well the other sensors agree with it."""
        tr = self.s.tick["traces"].get(quantity)
        if tr is None:
            return {"error": f"unknown quantity {quantity}", "known": sorted(self.labels)}
        def cand(c: dict[str, Any] | None) -> dict[str, Any] | None:
            if not c:
                return None
            return {"method": c["method"], "rule": c["rule"], "value": _r(c["value"]), "interval_90": [_r(c["lo"]), _r(c["hi"])],
                    "uses": c["sensors"], "calibration_cases": c["n_cal"]}
        return {"quantity": quantity, "path": tr["path"], "chosen": cand(tr.get("chosen")),
                "alternatives": [cand(c) for c in tr.get("candidates") or []][:4],
                "cross_check_prediction": cand(tr.get("shadow")), "agreement_z": _r(tr.get("agreement_z"), 2)}

    def recent_events(self, seconds: float = 60.0) -> dict[str, Any]:
        """Engine events (sensor failed, recovered, fault injected, ...) in the last N seconds of session time."""
        t = self.s.tick["t"]
        evs = [{k: _r(v, 2) for k, v in e.items() if k not in ("hash",)} for e in self.s.events
               if e.get("t", 0) >= t - float(seconds)]
        return {"t": t, "seconds": seconds, "events": evs[-30:]}

    def history(self, quantity: str, seconds: float = 30.0) -> dict[str, Any]:
        """Summary of one quantity over the last N seconds: min, max, mean, and how much of the time it was
        measured vs inferred."""
        t = self.s.tick["t"]
        rows = [h for h in self.s.history if h["t"] >= t - float(seconds) and quantity in h["estimates"]]
        if not rows:
            return {"error": f"no history for {quantity}"}
        vals = [r["estimates"][quantity][0] for r in rows if r["estimates"][quantity][0] is not None]
        prov = [r["estimates"][quantity][3] for r in rows]
        share = {p: round(prov.count(p) / len(prov), 2) for p in sorted(set(prov))}
        return {"quantity": quantity, "from_t": rows[0]["t"], "to_t": rows[-1]["t"],
                "min": _r(min(vals)) if vals else None, "max": _r(max(vals)) if vals else None,
                "mean": _r(sum(vals) / len(vals)) if vals else None, "share_of_time_by_provenance": share}

    def outage_reports(self) -> dict[str, Any]:
        """Finished outages: how long each sensor was out and, after it came back, how often its real readings fell
        inside the interval the engine had inferred while it was gone."""
        return {"reports": [{k: _r(v, 3) for k, v in r.items()} for r in self.s.reports[-10:]]}

    SPECS: list[tuple[str, dict[str, Any]]] = [
        ("sensor_health", {}), ("readings", {}),
        ("explain", {"quantity": {"type": "string", "description": "quantity id, e.g. view.motion"}}),
        ("recent_events", {"seconds": {"type": "number", "description": "look-back window in seconds (default 60)"}}),
        ("history", {"quantity": {"type": "string", "description": "quantity id"},
                     "seconds": {"type": "number", "description": "look-back window in seconds (default 30)"}}),
        ("outage_reports", {}),
    ]

    def schemas(self) -> list[dict[str, Any]]:
        out = []
        for name, props in self.SPECS:
            fn = getattr(self, name)
            required = [k for k in props if k in ("quantity",)]
            out.append({"type": "function", "function": {
                "name": name, "description": " ".join((fn.__doc__ or "").split()),
                "parameters": {"type": "object", "properties": props, "required": required}}})
        return out

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in {n for n, _ in self.SPECS}:
            return {"error": f"no tool {name}"}
        allowed = dict(self.SPECS)[name]
        clean = {k: v for k, v in (args or {}).items() if k in allowed}
        try:
            return getattr(self, name)(**clean)
        except (TypeError, ValueError) as e:
            return {"error": str(e)}


# ---- validator ------------------------------------------------------------------------------------------------
NUM = re.compile(r"(?<![\w.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?")
INFER_WORDS = re.compile(r"infer|estimat|predict|reconstruct|worked out|not measured|AI[- ]", re.I)
MEASURE_WORDS = re.compile(r"\bmeasur|\bobserv|\bread(?:s|ing)? (?:from|by)\b", re.I)


@dataclass
class Fact:
    value: float
    where: str                    # tool path, e.g. readings/view.motion/value
    quantity: str | None = None
    provenance: str | None = None
    field: str = ""
    label: str | None = None


def collect_facts(results: list[tuple[str, dict[str, Any]]]) -> list[Fact]:
    facts: list[Fact] = []

    def walk(x: Any, path: str, ctx: dict[str, Any]) -> None:
        if isinstance(x, dict):
            c = dict(ctx)
            if "quantity" in x:
                c["quantity"] = x["quantity"]
            if "provenance" in x:
                c["provenance"] = x["provenance"]
            if "label" in x and "quantity" in x:
                c["label"] = x["label"]
            for k, v in x.items():
                walk(v, f"{path}/{k}", c)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]", ctx)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)):
            leaf = path.rsplit("/", 1)[-1]
            facts.append(Fact(float(x), path, ctx.get("quantity"), ctx.get("provenance"), leaf, ctx.get("label")))
        elif isinstance(x, str):
            # numbers inside the engine's own sentences, e.g. "No data for 13.2 s."
            for m in NUM.finditer(x):
                facts.append(Fact(float(m.group(0).replace("−", "-").replace(",", "")), path + "#text", None, None, "text"))

    for name, res in results:
        walk(res, name, {})
    return facts


def context_facts(question: str, calls: list[dict[str, Any]]) -> list[Fact]:
    """Numbers the user wrote, and the arguments the model used (e.g. 'the last 60 seconds')."""
    out = [Fact(float(m.group(0).replace(",", "")), "question", field="question") for m in NUM.finditer(question)]
    for c in calls:
        for k, v in (c.get("args") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(Fact(float(v), f"{c['tool']}({k})", field="argument"))
    return out


def _sentence(text: str, pos: int) -> str:
    starts = [m.end() for m in re.finditer(r"[.!?]\s|\n", text[:pos])]
    s0 = starts[-1] if starts else 0
    m = re.search(r"[.!?](\s|$)|\n", text[pos:])
    return text[s0: pos + (m.start() + 1 if m else len(text) - pos)]


def _names(f: Fact) -> list[str]:
    """Ways a sentence can name a reading: its id, written as words or by its parts ('speech activity', 'motion'),
    its label without the qualifier in brackets ('view motion'), or the label's last word ('speed', 'level')."""
    out: list[str] = []
    if f.quantity:
        parts = re.split(r"[._]", f.quantity.lower())
        out += [f.quantity.lower(), " ".join(parts), *parts]
    if f.label:
        label = re.sub(r"\(.*?\)", "", f.label.lower()).strip()
        if label:
            out += [label, label.split()[-1]]
    return [n for n in out if len(n) > 2]


def check_answer(text: str, facts: list[Fact]) -> dict[str, Any]:
    if not text.strip():
        return {"ok": False, "numbers": [], "empty": True}
    readings = {f.quantity: f for f in facts if f.field == "value" and f.quantity}
    items = []
    for m in NUM.finditer(text):
        raw = m.group(0)
        v = float(raw.replace("−", "-").replace(",", ""))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** (-dec) + 0.005 * abs(v)
        matches = [f for f in facts if abs(f.value - v) <= tol or abs(abs(f.value) - abs(v)) <= tol and dec > 0]
        sent = _sentence(text, m.start())
        item: dict[str, Any] = {"text": raw, "ok": True, "issue": None, "source": None}
        if not matches:
            trivial = (dec == 0 and abs(v) <= 10) or raw in ("90", "95", "99") and "%" in text[m.end(): m.end() + 2]
            if not trivial:
                item.update(ok=False, issue="unverified: no tool returned this number")
        else:
            low = sent.lower()
            named = [f for f in matches if f.field == "value" and f.quantity and any(n in low for n in _names(f))]
            # Prefer the reading the sentence names, then any reading's value, then incidental matches (times, counts)
            best = named[0] if named else next((f for f in matches if f.field == "value" and f.quantity), matches[0])
            others = [q for q, f in readings.items() if q != best.quantity and any(n in low for n in _names(f))]
            if best.field == "value" and best.quantity and not named and others and \
                    not any(f.quantity in others for f in matches):
                # e.g. "the sound level is 1465" where 1465 is the shaft speed: right number, wrong reading
                item.update(ok=False, issue=f"attribution: this number is {best.quantity}, but the sentence is about "
                                            f"{others[0]}")
            item["source"] = {"where": best.where, "quantity": best.quantity, "provenance": best.provenance}
            if best.field == "value" and best.provenance == "AI_INFERRED":
                if not INFER_WORDS.search(sent):
                    item.update(ok=False, issue="provenance: an AI-inferred value stated without saying it is inferred")
                elif MEASURE_WORDS.search(sent) and not re.search(r"not (?:be )?measur", sent, re.I):
                    item.update(ok=False, issue="provenance: an AI-inferred value described as measured")
        items.append(item)
    return {"ok": all(i["ok"] for i in items), "numbers": items}


# ---- the loop ------------------------------------------------------------------------------------------------
Chat = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


def ollama_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    # Thinking stays ON: this model reasons either way, and with thinking off the reasoning leaks into the answer
    # (measured: slower, and full of scratch numbers). With it on, reasoning goes to a separate field we discard.
    messages = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
    body = {"model": MODEL, "messages": messages, "tools": tools, "stream": False, "think": True,
            "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 2048}, "keep_alive": "15m"}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=CALL_TIMEOUT_S) as r:
        d = json.loads(r.read())
    msg = d["message"]
    # Ollama's own counts; output tokens include the (discarded) thinking. Durations are reported in nanoseconds.
    msg["_usage"] = {"prompt_tokens": d.get("prompt_eval_count", 0), "output_tokens": d.get("eval_count", 0),
                     "model_seconds": d.get("total_duration", 0) / 1e9, "load_seconds": d.get("load_duration", 0) / 1e9,
                     "generate_seconds": d.get("eval_duration", 0) / 1e9}
    return msg


class ModelError(OSError):
    """The model service did not give an answer; the message is meant for the user."""


# ---- Gemini (Google's own REST API, standard library only) -----------------------------------------------------
def gemini_request(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Ollama-style messages -> a Gemini generateContent body. A model turn is sent back exactly as Gemini returned it
    (kept in "_raw"), because Gemini 3 models attach thought signatures to tool calls that must come back unchanged."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    contents: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "user":
            contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        elif m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            raw = m.get("_raw")
            if raw:
                contents.append(raw)
            else:
                parts = ([{"text": m["content"]}] if m.get("content") else []) + \
                        [{"functionCall": {"name": c["function"]["name"], "args": c["function"].get("arguments") or {}}}
                         for c in calls]
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            if calls:     # every call gets a response, in order; calls the loop did not run are answered as skipped
                answered = []
                while i + 1 < len(messages) and messages[i + 1]["role"] == "tool":
                    i += 1
                    answered.append(messages[i])
                parts = []
                for k, c in enumerate(calls):
                    fn = c["function"]
                    try:
                        res = json.loads(answered[k]["content"]) if k < len(answered) else {"error": "not run"}
                    except (ValueError, KeyError):
                        res = {"result": answered[k].get("content")}
                    fr: dict[str, Any] = {"name": fn["name"], "response": res if isinstance(res, dict) else {"result": res}}
                    if c.get("id"):
                        fr["id"] = c["id"]
                    parts.append({"functionResponse": fr})
                contents.append({"role": "user", "parts": parts})
        i += 1
    decls = []
    for t in tools:
        fn = t["function"]
        d: dict[str, Any] = {"name": fn["name"], "description": fn.get("description", "")}
        if fn.get("parameters", {}).get("properties"):
            d["parameters"] = fn["parameters"]
        decls.append(d)
    body: dict[str, Any] = {"contents": contents, "tools": [{"functionDeclarations": decls}],
                            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096,
                                                 "thinkingConfig": {"thinkingLevel": "low"}}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    return body


def gemini_message(d: dict[str, Any], model: str, seconds: float) -> dict[str, Any]:
    """A Gemini response -> an Ollama-style message (content, tool_calls) plus the raw turn and token usage."""
    cands = d.get("candidates") or []
    if not cands:
        why = (d.get("promptFeedback") or {}).get("blockReason") or "no answer"
        raise ModelError(f"Gemini returned no answer ({why}).")
    content = cands[0].get("content") or {"role": "model", "parts": []}
    parts = content.get("parts") or []
    text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
    calls = [{"function": {"name": p["functionCall"]["name"], "arguments": p["functionCall"].get("args") or {}},
              **({"id": p["functionCall"]["id"]} if p["functionCall"].get("id") else {})}
             for p in parts if "functionCall" in p]
    u = d.get("usageMetadata") or {}
    msg: dict[str, Any] = {"role": "assistant", "content": text, "_raw": {"role": "model", "parts": parts}, "_model": model,
                           "_usage": {"prompt_tokens": u.get("promptTokenCount", 0),
                                      "output_tokens": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                                      "model_seconds": seconds, "load_seconds": 0.0, "generate_seconds": seconds}}
    if calls:
        msg["tool_calls"] = calls
    return msg


def _gemini_post(path: str, body: dict[str, Any] | None, key: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(f"{GEMINI}/{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _http_detail(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read()).get("error", {}).get("message", "")[:200]
    except (ValueError, OSError, AttributeError):
        return ""


def gemini_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    key = _gemini_key
    if not key:
        raise ModelError("No Gemini API key set.")
    body = gemini_request(messages, tools)
    limited = []
    for model in GEMINI_MODELS:
        t0 = time.time()
        try:
            try:
                d = _gemini_post(f"models/{model}:generateContent", body, key, CALL_TIMEOUT_S)
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                # a model that does not take the thinking setting: ask once more without it
                b2 = {**body, "generationConfig": {k: v for k, v in body["generationConfig"].items() if k != "thinkingConfig"}}
                d = _gemini_post(f"models/{model}:generateContent", b2, key, CALL_TIMEOUT_S)
            return gemini_message(d, model, time.time() - t0)
        except urllib.error.HTTPError as e:
            if e.code in (429, 404, 503):          # rate limit, model not offered to this key, overloaded: next model
                limited.append(f"{model}: HTTP {e.code}")
                continue
            if e.code in (400, 401, 403):
                raise ModelError(f"Google did not accept the request (HTTP {e.code}): {_http_detail(e)} "
                                 "Check the API key.") from e
            raise ModelError(f"Gemini error HTTP {e.code}: {_http_detail(e)}") from e
        except (TimeoutError, urllib.error.URLError) as e:      # slow or unreachable: the next (lighter) model
            limited.append(f"{model}: {getattr(e, 'reason', None) or 'no answer in time'}")
            continue
    if limited and all("HTTP 429" in x for x in limited):
        raise ModelError("Gemini's free-tier limit was reached for every model tried (" + "; ".join(limited) +
                         "). Wait a minute and ask again; the daily limit resets at midnight Pacific time.")
    raise ModelError("Gemini did not answer (" + "; ".join(limited) + "). Try again in a moment.")


def set_gemini_key(key: str | None) -> None:
    """Use this key until the server stops (it is kept in memory only, never written to disk)."""
    global _gemini_key
    _gemini_key = (key or "").strip() or None


def check_gemini_key(key: str) -> str | None:
    """None if Google accepts the key, otherwise a short reason."""
    try:
        _gemini_post("models?pageSize=1", None, key.strip(), 10)
        return None
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {_http_detail(e) or 'rejected'}"
    except (urllib.error.URLError, OSError) as e:
        return f"could not reach Google ({e})"


def _ollama_models() -> list[str] | None:
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=2) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return None


def status() -> dict[str, Any]:
    """Which model would answer now. Only this computer's Ollama is contacted; Gemini is not called here."""
    names = _ollama_models() if PROVIDER in ("auto", "ollama") else None
    ollama_ok = names is not None and (MODEL in names or f"{MODEL}:latest" in names)
    gemini_ok = PROVIDER in ("auto", "gemini") and bool(_gemini_key)
    if ollama_ok:
        provider, model = "ollama", MODEL
    elif gemini_ok:
        provider, model = "gemini", GEMINI_MODELS[0]
    else:
        provider, model = None, MODEL
    return {"available": provider is not None, "provider": provider, "model": model, "local": provider == "ollama",
            "ollama": names is not None, "ollama_model": MODEL, "installed": names or [],
            "gemini_key": bool(_gemini_key), "gemini_models": GEMINI_MODELS, "mode": PROVIDER}


def backend() -> tuple[Chat, str, str]:
    """(chat function, provider, model) for the model that answers now; ModelError if none."""
    st = status()
    if st["provider"] == "ollama":
        return ollama_chat, "ollama", MODEL
    if st["provider"] == "gemini":
        return gemini_chat, "gemini", GEMINI_MODELS[0]
    raise ModelError("No model available.")


@dataclass
class Answer:
    question: str
    answer: str
    check: dict[str, Any]
    calls: list[dict[str, Any]] = field(default_factory=list)
    retried: bool = False
    model: str = MODEL
    seconds: float = 0.0
    t: float = 0.0
    timed_out: bool = False
    usage: dict[str, Any] = field(default_factory=dict)   # model calls and tokens, summed over the whole answer
    provider: str = "ollama"

    def to_dict(self) -> dict[str, Any]:
        return {"question": self.question, "answer": self.answer, "check": self.check, "tool_calls": self.calls,
                "retried": self.retried, "model": self.model, "seconds": round(self.seconds, 1), "t": self.t,
                "timed_out": self.timed_out, "usage": self.usage, "provider": self.provider,
                "local": self.provider == "ollama"}


class _OutOfTime(Exception):
    pass


def ask(question: str, snap: Snapshot, chat: Chat | None = None, deadline_s: float = DEADLINE_S) -> Answer:
    t0 = time.time()
    if chat is None:
        chat, provider, model = backend()
    else:
        provider, model = ("gemini", GEMINI_MODELS[0]) if chat is gemini_chat else ("ollama", MODEL)
    used = {"model": model}
    tools = Tools(snap)
    schemas = tools.schemas()
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Device: {snap.profile['device'].get('label', snap.profile['profile'])}. "
                                    f"Session time t = {snap.tick['t']} s.\n\nQuestion: {question}"}]
    results: list[tuple[str, dict[str, Any]]] = []
    calls: list[dict[str, Any]] = []
    usage: dict[str, Any] = {"model_calls": 0, "prompt_tokens": 0, "output_tokens": 0, "model_seconds": 0.0, "load_seconds": 0.0,
                             "generate_seconds": 0.0}

    def run(messages: list[dict[str, Any]]) -> str:
        nudged = False
        for _ in range(MAX_ROUNDS + 1):
            if time.time() - t0 >= deadline_s:
                raise _OutOfTime
            msg = chat(messages, schemas)
            used["model"] = msg.pop("_model", used["model"])
            usage["model_calls"] += 1
            for k, v in (msg.pop("_usage", None) or {}).items():
                if k in usage:
                    usage[k] += v
            tc = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content", ""), **({"tool_calls": tc} if tc else {}),
                             **({"_raw": msg["_raw"]} if msg.get("_raw") else {})})
            if not tc:
                text = strip_think(msg.get("content", ""))
                if text or nudged:
                    return text
                # The model spent its output budget thinking and gave no answer: ask it to answer now.
                nudged = True
                messages.append({"role": "user", "content": "Give your final answer now, in two to four sentences, "
                                                            "using only the tool results above."})
                continue
            for c in tc[:6]:
                fn = c.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                res = tools.call(name, args)
                results.append((name, res))
                calls.append({"tool": name, "args": args})
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(res)})
        return "I could not finish looking this up."

    # Always ground the first answer in the current health and readings, even if the model skips the tools.
    for name in ("sensor_health", "readings"):
        res = tools.call(name, {})
        results.append((name, res))
    msgs.append({"role": "user", "content": "Current state, from the tools:\n" + json.dumps(
        {"sensor_health": results[0][1], "readings": results[1][1]})})
    out_of_time = (f"Stopped after {deadline_s:.0f} s without a checked answer. Try a narrower question, e.g. about one "
                   "sensor or one reading.")
    try:
        text = run(msgs)
    except _OutOfTime:
        return Answer(question, out_of_time, {"ok": False, "numbers": [], "timed_out": True}, calls, False, used["model"],
                      time.time() - t0, snap.tick["t"], timed_out=True, usage=usage, provider=provider)
    check = check_answer(text, collect_facts(results) + context_facts(question, calls))
    retried = False
    if not check["ok"] and time.time() - t0 < deadline_s:
        retried = True
        issues = "; ".join(f"'{i['text']}': {i['issue']}" for i in check["numbers"] if not i["ok"]) or "the answer was empty"
        msgs.append({"role": "user", "content": "A validator checked your answer against the tool results and found: "
                     f"{issues}. Rewrite the answer: use only numbers the tools returned, and say 'inferred' with the "
                     "90% interval for every AI_INFERRED value."})
        try:
            text = run(msgs)
        except _OutOfTime:      # keep the first draft, shown with its failed check
            return Answer(question, text, {**check, "timed_out": True}, calls, retried, used["model"], time.time() - t0,
                          snap.tick["t"], timed_out=True, usage=usage, provider=provider)
        check = check_answer(text, collect_facts(results) + context_facts(question, calls))
    return Answer(question, text, check, calls, retried, used["model"], time.time() - t0, snap.tick["t"], usage=usage,
                  provider=provider)


def strip_think(s: str) -> str:
    """The answer as plain text: no reasoning block, and inline LaTeX (some models write "$t = 4.5$ s") written out."""
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S)
    s = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", s)          # \text{ s} -> " s"
    s = re.sub(r"\$([^$\n]{1,80})\$", r"\1", s)                       # $...$ -> ...
    return re.sub(r"\\([%,;!])", lambda m: "%" if m.group(1) == "%" else "", s).strip()   # \% -> %, thin spaces out
