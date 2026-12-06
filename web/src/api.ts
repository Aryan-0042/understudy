import { useEffect, useRef, useState } from 'react'
import { PREVIEW, previewBlocked, previewGet, previewPause, previewPaused, previewSession, previewTicks } from './preview'
import type { AgentAnswer, AgentStatus, CalibrationState, DeviceInfo, Evaluation, LinkInfo, LinkStatus, Readiness, SessionInfo, StoryInfo, Tick } from './types'

const BASE = (import.meta.env.VITE_API as string | undefined) ?? ''

/** What a preview visitor tried, named in the 'needs the engine' message. */
function feature(path: string): string {
  if (/\/faults/.test(path)) return 'Break and Repair'
  if (/\/ask|\/agent/.test(path)) return 'Ask the engine'
  if (/\/tape|\/replays/.test(path)) return 'Tapes'
  if (/\/audit\/verify/.test(path)) return 'Verifying the audit chain'
  if (/\/control/.test(path)) return 'Steering the glasses'
  if (/\/live\//.test(path)) return 'A live phone or webcam'
  return 'This'
}

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  if (PREVIEW) {
    if ((init?.method ?? 'GET') !== 'GET' || /\/tape|\/audit\/verify|\/live\//.test(path)) return previewBlocked(feature(path))
    return previewGet<T>(path)
  }
  const r = await fetch(BASE + path, { headers: { 'content-type': 'application/json' }, ...init })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json() as Promise<T>
}

export const api = {
  createSession: (device: string, opts: { speed?: number; story?: string; link?: string } = {}) => PREVIEW
    ? previewSession(device, opts.story) : j<SessionInfo>('/v1/sessions', { method: 'POST', body: JSON.stringify({ device, speed: opts.speed ?? 1, story: opts.story, link: opts.link }) }),
  close: (sid: string) => PREVIEW ? Promise.resolve(null) : j(`/v1/sessions/${sid}`, { method: 'DELETE' }),
  stories: () => j<StoryInfo[]>('/v1/stories'),
  tape: (sid: string) => j<Record<string, unknown>>(`/v1/sessions/${sid}/tape`),
  replay: (tape: unknown, speed = 1) =>
    j<SessionInfo>(`/v1/replays?speed=${speed}`, { method: 'POST', body: JSON.stringify(tape) }),
  inject: (sid: string, sensor: string, kind: string, severity = 1) =>
    j(`/v1/sessions/${sid}/faults`, { method: 'POST', body: JSON.stringify({ sensor, kind, severity }) }),
  clear: (sid: string, sensor?: string) =>
    j(`/v1/sessions/${sid}/faults${sensor ? `?sensor=${encodeURIComponent(sensor)}` : ''}`, { method: 'DELETE' }),
  control: (sid: string, yaw_rate: number, seconds = 0.6) =>
    j(`/v1/sessions/${sid}/control`, { method: 'POST', body: JSON.stringify({ yaw_rate, seconds }) }),
  storyNext: (sid: string) => PREVIEW ? Promise.resolve(null) : j(`/v1/sessions/${sid}/story`, { method: 'POST', body: JSON.stringify({ action: 'next' }) }),
  storyHold: (sid: string, hold: boolean) => PREVIEW ? Promise.resolve(null) :
    j(`/v1/sessions/${sid}/story`, { method: 'POST', body: JSON.stringify({ action: 'hold', hold }) }),
  pause: (sid: string, paused: boolean) => PREVIEW ? Promise.resolve(previewPause(sid, paused)) : j(`/v1/sessions/${sid}/pause?paused=${paused}`, { method: 'POST' }),
  verify: (sid: string) =>
    j<{ ok: boolean; first_bad_index: number | null; entries: number; head: string }>(`/v1/sessions/${sid}/audit/verify`),
  devices: () => j<DeviceInfo[]>('/v1/devices'),
  readiness: (device: string) => j<Readiness>(`/v1/devices/${device}/readiness`),
  createLink: () => j<LinkInfo>('/v1/live/links', { method: 'POST' }),
  linkStatus: (code: string) => j<LinkStatus>(`/v1/live/links/${code}`),
  calibrate: (code: string, seconds: number, device = 'phone-live') =>
    j<CalibrationState>(`/v1/live/links/${code}/calibrate`, { method: 'POST', body: JSON.stringify({ seconds, device }) }),
  calibration: (device = 'phone-live') => j<CalibrationState>(`/v1/live/calibration?device=${device}`),
  agent: () => j<AgentStatus>('/v1/agent'),
  setGeminiKey: (key: string) => j<AgentStatus>('/v1/agent/gemini-key', { method: 'POST', body: JSON.stringify({ key }) }),
  forgetGeminiKey: () => j<AgentStatus>('/v1/agent/gemini-key', { method: 'DELETE' }),
  evaluation: () => j<Evaluation>('/v1/evaluation'),
  // the server stops a question after 150 s; the browser gives up a little later
  ask: (sid: string, question: string) =>
    j<AgentAnswer>(`/v1/sessions/${sid}/ask`, { method: 'POST', body: JSON.stringify({ question }), signal: AbortSignal.timeout(170_000) }),
}

export type Conn = 'connecting' | 'open' | 'closed'
export const HISTORY = 240 // ticks kept client-side (60 s at 4 Hz)

/** Subscribe to a session's tick stream; keeps a rolling window and reconnects on drop. */
/** Stream error meaning the server no longer has the session (not a failure of the engine). */
export const SESSION_GONE = 'session-gone'

export function useStream(sid: string | null) {
  const [tick, setTick] = useState<Tick | null>(null)
  const [conn, setConn] = useState<Conn>('connecting')
  const [error, setError] = useState<string | null>(null)
  const hist = useRef<Tick[]>([])

  useEffect(() => {
    if (!sid) return
    hist.current = []
    setError(null)
    if (PREVIEW) {
      let stop = false
      let timer: number | undefined
      setConn('connecting')
      previewTicks(sid).then((ticks) => {
        if (stop) return
        setConn('open')
        const play = sid.split('~')[1] ?? '0'
        let i = 0
        timer = window.setInterval(() => {
          if (previewPaused(sid)) return
          if (i >= ticks.length) { window.clearInterval(timer); return }      // end of the recording: hold the last frame
          const raw = ticks[i++]
          const prev = hist.current[hist.current.length - 1]
          // a recorded frame is kept only every other tick: show the last one in between
          const t = { ...raw, run_id: `${raw.run_id}.${play}`, view: 'view' in raw ? raw.view : prev?.view } as Tick
          hist.current.push(t)
          if (hist.current.length > HISTORY) hist.current.splice(0, hist.current.length - HISTORY)
          setTick(t)
        }, 250)
      }).catch((e) => { if (!stop) setError(String(e)) })
      return () => { stop = true; window.clearInterval(timer) }
    }
    let ws: WebSocket | null = null
    let stop = false
    let retry: number | undefined
    const open = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const host = BASE ? new URL(BASE).host : location.host
      ws = new WebSocket(`${proto}://${host}/v1/sessions/${sid}/stream`)
      setConn('connecting')
      ws.onopen = () => setConn('open')
      ws.onmessage = (m) => {
        const msg = JSON.parse(m.data) as Tick | { type: 'error'; message: string }
        if ('type' in msg && msg.type === 'error') { setError(msg.message); stop = true; return }   // the session failed
        const t = msg as Tick
        const h = hist.current
        if (h.length && t.t <= h[h.length - 1].t) return
        h.push(t)
        if (h.length > HISTORY) h.splice(0, h.length - HISTORY)
        setTick(t)
      }
      ws.onclose = (e) => {
        setConn('closed')
        if (e.code === 4404 && !stop) setError(SESSION_GONE)     // the server restarted, or reaped an unwatched session
        if (!stop && e.code !== 4404 && e.code !== 4500) retry = window.setTimeout(open, 1500)
      }
    }
    open()
    const ping = window.setInterval(() => ws?.readyState === 1 && ws.send('ping'), 15000)
    return () => {
      stop = true
      window.clearInterval(ping)
      window.clearTimeout(retry)
      ws?.close()
    }
  }, [sid])

  return { tick, conn, history: hist, error }
}
