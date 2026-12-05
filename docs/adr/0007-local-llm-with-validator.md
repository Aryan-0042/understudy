# 7. Ask the engine: a local model behind read-only tools and a validator

**Decision.** Questions are answered by a small local model (Qwen3-4B on Ollama) that sees the session only through
read-only tools over a frozen snapshot. Its answer is checked: every number must match a tool result, and every
AI-inferred value must be described as inferred in the same sentence. A failed check gets one retry; the result is
shown with the check, number by number.

**Why.** An LLM that explains the engine must not reintroduce the very error the engine prevents (an inference stated
as a fact), and must not invent numbers. Running locally keeps sensor data on the machine and costs nothing.

**Limits.** The validator checks numbers and provenance wording, not whether the explanation is correct.

**Addendum (3 Dec): Google Gemini as a second backend.** Computers without a local model (no GPU, no Ollama) can use
Google Gemini with a free API key (default `gemini-3.5-flash-lite`, then `gemini-3.8-flash` if it is busy or rate
limited; chosen by measurement: on 3 Dec 3.8 Flash answered most calls with HTTP 503 "high demand", while Flash-Lite
passed all 11 evaluation questions on the first try, median 10 s). Same
tools, same validator, same retry; only the model changes, which the validator makes safe to do. The trade-off is
privacy: the question and the tool results go to Google, which may use free-tier data to improve its products, so the
console says so and Ollama is used whenever it is available (`UNDERSTUDY_LLM=auto`). The key is kept in the server's
memory only.
