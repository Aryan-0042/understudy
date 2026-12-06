import { Fragment, useEffect, useState } from 'react'
import { api } from '../api'
import type { AgentAnswer, AgentStatus } from '../types'

const SUGGEST: Record<string, string[]> = {
  'pump-motor-twin': ['Which sensors are failing, and why?', 'Is the shaft speed measured or inferred right now?', 'What happened in the last minute?'],
  'ar-glasses-twin': ['Is someone speaking, and how do you know?', 'Why is the gyro marked failed?', 'What happened in the last minute?'],
  'skab-pump': ['Which readings are inferred right now?', 'Has any sensor failed in this recording?', 'How reliable is the motor temperature?'],
  'phone-live': ['Is the camera working?', 'How is view motion being worked out right now?', 'What happened in the last minute?'],
}
const NUM = /(?<![\w.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?/g
const KEY_URL = 'https://aistudio.google.com/apikey'

/** "503 {"detail":"..."}" -> the detail text */
function errText(e: unknown): string {
  const s = String(e).replace(/^Error: \d+ /, '')
  try { const d = JSON.parse(s).detail; return typeof d === 'string' ? d : s } catch { return s }
}

/** A model answers questions about this session through read-only tools: Ollama on this computer, or Google Gemini
 * with a free key. Its answer is checked number by number against what the tools returned; inferred values must be
 * called inferred. */
export function AskPanel({ sid, device, onClose }: { sid: string; device: string; onClose: () => void }) {
  const [status, setStatus] = useState<AgentStatus | null>(null)
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [log, setLog] = useState<AgentAnswer[]>([])
  const [key, setKey] = useState('')
  const [keyBusy, setKeyBusy] = useState(false)

  useEffect(() => { api.agent().then(setStatus).catch(() => setStatus(null)) }, [])

  const saveKey = async () => {
    if (!key.trim() || keyBusy) return
    setKeyBusy(true)
    setErr(null)
    try { setStatus(await api.setGeminiKey(key.trim())); setKey('') } catch (e) { setErr(errText(e)) } finally { setKeyBusy(false) }
  }
  const forgetKey = async () => { try { setStatus(await api.forgetGeminiKey()) } catch (e) { setErr(errText(e)) } }

  const send = async (question: string) => {
    if (!question.trim() || busy) return
    setBusy(true)
    setErr(null)
    try {
      const a = await api.ask(sid, question.trim())
      setLog((l) => [a, ...l].slice(0, 8))
      setQ('')
    } catch (e) { setErr(errText(e)) } finally { setBusy(false) }
  }

  return (
    <aside className="ask" aria-label="Ask the engine">
      <header>
        <div>
          <div className="eyebrow">Ask the engine</div>
          <div className="faint small">{!status ? 'checking…'
            : status.provider === 'ollama' ? `${status.model} · runs on this computer`
              : status.provider === 'gemini' ? `${status.model} · Google Gemini, online`
                : 'no model connected'}</div>
        </div>
        <button className="btn" onClick={onClose} aria-label="Close">Close</button>
      </header>
      {status && !status.available && (
        <div className="ask-note ask-setup">
          <p><b>Quickest: a free Google Gemini key.</b> Get one at{' '}
            <a href={KEY_URL} target="_blank" rel="noreferrer">aistudio.google.com/apikey</a> (a Google account, about a
            minute), then paste it here.</p>
          <form className="ask-key" onSubmit={(e) => { e.preventDefault(); void saveKey() }}>
            <input type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder="Gemini API key"
              autoComplete="off" spellCheck={false} aria-label="Gemini API key" disabled={keyBusy} />
            <button className="btn solid" disabled={keyBusy || key.trim().length < 10}>{keyBusy ? 'Checking…' : 'Use key'}</button>
          </form>
          <p className="faint small">The key stays in this server&apos;s memory until it stops; it is never saved. With
            Gemini, your question and this session&apos;s readings are sent to Google, which may use free-tier data to
            improve its products.</p>
          <p className="faint small">Or keep everything on this computer: {status.ollama
            ? <>install the local model once, <span className="mono">ollama pull {status.ollama_model}</span></>
            : <>install <a href="https://ollama.com" target="_blank" rel="noreferrer">Ollama</a>, then{' '}
              <span className="mono">ollama pull {status.ollama_model}</span> (about 2.5 GB; a GPU helps)</>}.</p>
        </div>
      )}
      {status?.provider === 'gemini' && (
        <p className="faint small ask-privacy">Answers come from Google Gemini: your question and this session&apos;s
          readings are sent to Google. <button className="linkish" onClick={() => void forgetKey()}>Forget the key</button></p>
      )}
      <form onSubmit={(e) => { e.preventDefault(); void send(q) }}>
        <textarea value={q} onChange={(e) => setQ(e.target.value)} rows={2} maxLength={500} placeholder="Why is the camera marked failed?"
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send(q) } }} disabled={busy} />
        <button className="btn solid" disabled={busy || !q.trim()}>{busy ? 'Thinking…' : 'Ask'}</button>
      </form>
      <div className="ask-suggest">
        {(SUGGEST[device] ?? SUGGEST['pump-motor-twin']).map((s) => (
          <button key={s} className="ask-chip" disabled={busy} onClick={() => void send(s)}>{s}</button>
        ))}
      </div>
      {err && <p className="err">{err}</p>}
      {log.map((a, i) => <AnswerView key={`${a.t}-${i}`} a={a} />)}
      <p className="faint small">The model only reads this session (sensor health, readings, traces, events) as of the
        moment you ask; it cannot change anything. Underlined numbers were checked against the engine.</p>
    </aside>
  )
}

function AnswerView({ a }: { a: AgentAnswer }) {
  const bad = a.check.numbers.filter((n) => !n.ok)
  const inferred = a.check.numbers.filter((n) => n.ok && n.source?.provenance === 'AI_INFERRED').length
  // re-split the answer at the same numbers the validator saw, in order
  const parts: (string | { text: string; k: number })[] = []
  let last = 0, k = 0
  for (const m of a.answer.matchAll(NUM)) {
    parts.push(a.answer.slice(last, m.index), { text: m[0], k: k++ })
    last = (m.index ?? 0) + m[0].length
  }
  parts.push(a.answer.slice(last))
  return (
    <article className="ask-a">
      <div className="ask-q">{a.question}<span className="faint small"> · t = {a.t.toFixed(1)} s</span></div>
      <p>{parts.map((p, i) => typeof p === 'string' ? <Fragment key={i}>{p}</Fragment> : (() => {
        const n = a.check.numbers[p.k]
        if (!n) return <Fragment key={i}>{p.text}</Fragment>
        const title = n.ok ? (n.source ? `${n.source.quantity ?? ''} ${n.source.provenance ?? ''} · ${n.source.where}` : 'not checked (small count)') : n.issue ?? ''
        return <span key={i} className={`num ${n.ok ? (n.source ? (n.source.provenance === 'AI_INFERRED' ? 'ai' : 'ok') : '') : 'bad'}`} title={title}>{p.text}</span>
      })())}</p>
      <div className={`ask-check ${a.check.ok ? 'ok' : 'bad'}`}>
        {a.check.ok
          ? `✓ ${a.check.numbers.filter((n) => n.source).length} numbers checked against the engine${inferred ? `; ${inferred} inferred value${inferred > 1 ? 's' : ''} labelled as inferred` : ''}`
          : bad.length === 0 ? '✗ the model gave no answer; try asking more specifically'
            : `✗ ${bad.length} problem${bad.length > 1 ? 's' : ''}: ${bad.map((b) => `${b.text} (${b.issue})`).join('; ')}`}
        {a.retried && ' · first draft failed the check and was rewritten'}
      </div>
      <details>
        <summary className="faint small">How this was answered · {a.tool_calls.length} tool call{a.tool_calls.length === 1 ? '' : 's'} · {a.seconds} s · {a.model}{a.provider === 'gemini' ? ' (Google, online)' : a.provider === 'ollama' ? ' (on this computer)' : ''}{a.usage ? ` · ${a.usage.prompt_tokens.toLocaleString()} tokens in, ${a.usage.output_tokens.toLocaleString()} out` : ''}</summary>
        <ul className="mono small">
          <li>sensor_health() and readings(): always provided first</li>
          {a.tool_calls.map((c, i) => <li key={i}>{c.tool}({Object.entries(c.args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ')})</li>)}
        </ul>
      </details>
    </article>
  )
}
