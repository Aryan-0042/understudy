import { useCallback, useEffect, useRef, useState } from 'react'
import { api, SESSION_GONE, useStream } from './api'
import { AskPanel } from './components/AskPanel'
import { Narration } from './components/Narration'
import { ThemeToggle } from './components/ThemeToggle'
import { Wordmark } from './components/Wordmark'
import { shortHash } from './format'
import { PREVIEW, previewBlocked, repoUrl } from './preview'
import type { EngineEvent, SessionInfo, StoryInfo } from './types'
import { About } from './views/About'
import { Checklist } from './views/Checklist'
import { Console } from './views/Console'
import { EngineView } from './views/EngineView'
import { Gallery } from './views/Gallery'
import { PhonePage } from './views/PhonePage'
import { PhonePair } from './views/PhonePair'
import { Readiness } from './views/Readiness'

// Hash routes: #/ · #/checklist · #/d/<device> · #/d/<device>/engine/<quantity> · #/phone/<code> (on the phone)
type Route =
  | { page: 'gallery' }
  | { page: 'checklist' }
  | { page: 'about' }
  | { page: 'console'; device: string }
  | { page: 'engine'; device: string; q: string }
  | { page: 'readiness'; device: string }
  | { page: 'phone'; code: string; face: boolean }

const LIVE_DEVICES = new Set(['phone-live', 'webcam-live'])   // paired and calibrated before a session starts
const isLive = (d: string | null | undefined) => !!d && LIVE_DEVICES.has(d)

function parse(h: string): Route {
  const p = h.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent)
  if (p[0] === 'phone' && p[1]) return { page: 'phone', code: p[1], face: p[2] === 'face' }
  if (p[0] === 'checklist') return { page: 'checklist' }
  if (p[0] === 'about') return { page: 'about' }
  if (p[0] === 'd' && p[1] && p[2] === 'readiness') return { page: 'readiness', device: p[1] }
  if (p[0] === 'd' && p[1]) return p[2] === 'engine' ? { page: 'engine', device: p[1], q: p[3] ?? '' } : { page: 'console', device: p[1] }
  return { page: 'gallery' }
}
const go = (path: string) => { if (location.hash !== `#${path}`) location.hash = path }
const DEFAULT_DEVICE = 'pump-motor-twin'

type Start = { device: string; story?: string; link?: string } | { tape: unknown }

export default function App() {
  const [route, setRoute] = useState<Route>(() => parse(location.hash))
  useEffect(() => {
    const f = () => setRoute(parse(location.hash))
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  const device = route.page === 'console' || route.page === 'engine' ? route.device : null

  // ---- session lifecycle: one session at a time; starting a new one closes the old ----
  const [session, setSession] = useState<SessionInfo | null>(null)
  const current = useRef<SessionInfo | null>(null)
  const pending = useRef(false)
  const [err, setErr] = useState<string | null>(null)
  const begin = useCallback(async (req: Start) => {
    pending.current = true
    setErr(null)
    try {
      const s = 'tape' in req ? await api.replay(req.tape) : await api.createSession(req.device, { story: req.story, link: req.link })
      const old = current.current
      current.current = s
      setSession(s)
      if (old) api.close(old.session_id).catch(() => undefined)
      return s
    } catch (e) {
      setErr(String(e))
      return null
    } finally {
      pending.current = false
    }
  }, [])
  // A live phone needs pairing first, so it never starts on its own.
  useEffect(() => {
    if (device && !isLive(device) && !pending.current && current.current?.device !== device) void begin({ device })
  }, [device, begin])
  const [pairOpen, setPairOpen] = useState(false)
  const [askOpen, setAskOpen] = useState(false)
  // preview: a short note when something needs the engine
  const [blocked, setBlocked] = useState<string | null>(null)
  useEffect(() => {
    if (!PREVIEW) return
    let hide: number | undefined
    const f = (e: Event) => {
      setBlocked((e as CustomEvent<string>).detail)
      window.clearTimeout(hide)
      hide = window.setTimeout(() => setBlocked(null), 6000)
    }
    window.addEventListener('preview-blocked', f)
    return () => { window.removeEventListener('preview-blocked', f); window.clearTimeout(hide) }
  }, [])
  const [calibrated, setCalibrated] = useState(false)
  const [devs, setDevs] = useState<{ id: string; title: string }[]>([])
  useEffect(() => { api.devices().then((ds) => setDevs(ds.map((d) => ({ id: d.id, title: d.title })))).catch(() => undefined) }, [])
  useEffect(() => {
    if (!isLive(device)) return
    setCalibrated(false)
    api.devices().then((ds) => setCalibrated(!!ds.find((d) => d.id === device)?.trained)).catch(() => undefined)
  }, [device])
  const onCalibrated = useCallback(() => setCalibrated(true), [])
  const showPair = isLive(device) && (pairOpen || !session || session.device !== device)
  useEffect(() => () => { if (current.current) void api.close(current.current.session_id).catch(() => undefined) }, [])

  const { tick, conn, history, error: streamError } = useStream(session?.session_id ?? null)

  // Events arrive once each (a pending list per tick); accumulate them per run.
  const events = useRef<EngineEvent[]>([])
  const seen = useRef<string | null>(null)
  if (tick && seen.current !== `${tick.run_id}:${tick.t}`) {
    if (!seen.current?.startsWith(`${tick.run_id}:`)) events.current = []
    seen.current = `${tick.run_id}:${tick.t}`
    events.current.push(...tick.events)
    if (events.current.length > 300) events.current.splice(0, events.current.length - 300)
  }

  // ---- story follow mode: jump to what each chapter talks about ----
  const [follow, setFollow] = useState(true)
  const [endedStory, setEndedStory] = useState<string | null>(null)   // hide the bar at once, before the new session starts
  const lastChapter = useRef<string>('')
  const story = tick?.story
  useEffect(() => {
    if (!story?.chapter || !session) return
    const key = `${story.id}:${story.index}`
    if (key === lastChapter.current || !follow) return
    lastChapter.current = key
    const { view, focus } = story.chapter
    go(view === 'engine' && focus ? `/d/${session.device}/engine/${focus}` : `/d/${session.device}`)
  }, [story, follow, session])

  const playStory = (s: StoryInfo | string, open?: 'console' | 'engine') => {
    const id = typeof s === 'string' ? s : s.id
    const dev = typeof s === 'string' ? DEFAULT_DEVICE : s.device
    lastChapter.current = ''
    setFollow(true)
    void begin({ device: dev, story: id }).then(() => { if (!open || open === 'console') go(`/d/${dev}`) })
  }

  // ---- flight recorder ----
  const fileIn = useRef<HTMLInputElement>(null)
  const tapeMenu = useRef<HTMLDetailsElement>(null)
  const saveTape = async () => {
    if (!session) return
    const t = await api.tape(session.session_id)
    const url = URL.createObjectURL(new Blob([JSON.stringify(t, null, 2)], { type: 'application/json' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: `understudy-tape-${session.session_id}.json` })
    a.click()
    URL.revokeObjectURL(url)
  }
  const loadTape = async (f: File) => {
    try {
      const tape = JSON.parse(await f.text())
      const s = await begin({ tape })
      if (s) go(`/d/${s.device}`)
    } catch (e) { setErr(`Could not load tape: ${e}`) }
  }

  const profile = session?.profile
  const firstQ = profile?.quantities[0]?.id ?? ''
  const replay = tick?.replay
  const live = route.page === 'console' || route.page === 'engine'
  const navDevice = route.page === 'readiness' ? route.device : device
  const onDevice = route.page === 'console' || route.page === 'engine' || route.page === 'readiness'
  // Session tools and the story bar belong to the device on screen, never to a session left running elsewhere.
  const here = live && !!session && session.device === navDevice && !showPair
  useEffect(() => {
    document.documentElement.dataset.devbar = onDevice ? '1' : ''
  }, [onDevice])

  if (route.page === 'phone') return <PhonePage code={route.code} face={route.face} />

  return (
    <>
      {PREVIEW && (
        <div className="preview-strip" role="note"><b>Preview</b> · recorded runs of the real engine, replayed in your browser;
          nothing here is computed live. Break, Repair, Ask and phones need the engine: <a href={repoUrl()}>run it on your computer</a> (one command).</div>
      )}
      {PREVIEW && blocked && (
        <div className="preview-toast" role="status">{blocked} is not in this preview: it needs the engine running.{' '}
          <a href={repoUrl()}>Run it on your computer</a> to try it.</div>
      )}
      {/* Row 1, the same on every page: the site's three places. */}
      <header className="bar">
        <Wordmark onClick={() => go('/')} />
        <nav aria-label="Site">
          <button aria-current={route.page === 'gallery' || onDevice ? 'page' : undefined} onClick={() => go('/')}>Devices &amp; stories</button>
          <button aria-current={route.page === 'about' ? 'page' : undefined} onClick={() => go('/about')}>How it works</button>
          <button aria-current={route.page === 'checklist' ? 'page' : undefined} onClick={() => go('/checklist')}>Checklist</button>
        </nav>
        <div className="meta"><ThemeToggle /></div>
      </header>

      {/* Row 2, only inside a device: which device, its views, and the tools for its running session. */}
      {onDevice && navDevice && (
        <div className="devbar">
          <button className="back" onClick={() => go('/')} title="Back to all devices and stories">←</button>
          <select className="devsel" aria-label="Device" title="Switch device" value={navDevice}
            onChange={(e) => { setPairOpen(false); go(`/d/${e.target.value}`) }}>
            {(devs.length ? devs : [{ id: navDevice, title: navDevice }]).map((d) => <option key={d.id} value={d.id}>{d.title}</option>)}
          </select>
          <nav className="devtabs" aria-label="Device views">
            {isLive(navDevice) && (
              <button aria-current={showPair ? 'page' : undefined} onClick={() => { setPairOpen(true); go(`/d/${navDevice}`) }}>Pairing</button>
            )}
            <button aria-current={route.page === 'console' && !showPair ? 'page' : undefined} onClick={() => { setPairOpen(false); go(`/d/${navDevice}`) }}>Console</button>
            <button aria-current={route.page === 'engine' && !showPair ? 'page' : undefined}
              onClick={() => { setPairOpen(false); go(`/d/${navDevice}/engine/${route.page === 'engine' ? route.q : firstQ}`) }}>Engine</button>
            {navDevice === 'skab-pump' && (
              <button aria-current={route.page === 'readiness' ? 'page' : undefined} onClick={() => go(`/d/${navDevice}/readiness`)}>Readiness</button>
            )}
          </nav>
          {here && (
            <div className="meta">
              {tick?.mode && <span className="badge" style={{ color: tick.mode === 'REPLAY' ? 'var(--obs)' : tick.mode === 'RECORDED' ? 'var(--ok)' : 'var(--rec)' }}>{tick.mode}</span>}
              {replay && (
                <span className="hide-sm" title="Replays re-run the recorded seed and actions; the audit chain must come out identical.">
                  {replay.matches === null
                    ? `step ${replay.step} / ${replay.of}`
                    : replay.matches ? '✓ audit chain identical to original' : '✗ audit chain differs from original'}
                </span>
              )}
              {tick && <span className="tnum hide-sm hide-md">t {tick.t.toFixed(2)} s</span>}
              {tick && <span className="hide-sm hide-md">audit {shortHash(tick.audit_head)}</span>}
              <span title={conn}><span className="dot" style={{ background: conn === 'open' ? 'var(--ok)' : conn === 'connecting' ? 'var(--deg)' : 'var(--fail)' }} />
                <span className="hide-sm hide-md">{conn === 'open' ? 'live' : conn}</span></span>
              <span className="hide-sm" style={{ display: 'flex', gap: 6 }}>
                <button className="btn" aria-pressed={askOpen} onClick={() => { if (PREVIEW) { try { previewBlocked('Ask the engine') } catch { /* toast shown */ } return } setAskOpen((o) => !o) }}
                  title="Ask a language model (local Ollama or Gemini) about this session; its answer is checked against the engine">Ask</button>
                <details className="menu" ref={tapeMenu}>
                  <summary className="btn" title="Flight recorder: save this session, or replay a saved one exactly">Tape ▾</summary>
                  <div className="menu-list">
                    <button className="btn" onClick={() => { tapeMenu.current?.removeAttribute('open'); void saveTape() }}>Save tape</button>
                    <button className="btn" onClick={() => { tapeMenu.current?.removeAttribute('open'); fileIn.current?.click() }}>Load tape…</button>
                  </div>
                </details>
                <input ref={fileIn} type="file" accept="application/json,.json" hidden
                  onChange={(e) => { const f = e.target.files?.[0]; if (f) void loadTape(f); e.target.value = '' }} />
              </span>
            </div>
          )}
        </div>
      )}

      <div className={story && here && session?.session_id !== endedStory ? 'with-narr' : undefined}>
        {route.page === 'gallery' && (
          <Gallery onAbout={() => go('/about')} onOpen={(d) => { if (!isLive(d)) void begin({ device: d }); go(`/d/${d}`) }} onStory={(s) => playStory(s)}
            onReadiness={(d) => go(`/d/${d}/readiness`)}
            onChecklist={() => go('/checklist')} />
        )}
        {route.page === 'readiness' && <Readiness device={route.device} onOpen={() => go(`/d/${route.device}`)} />}
        {route.page === 'about' && (
          <About onStory={() => playStory('speed-without-tacho')} onChecklist={() => go('/checklist')} />
        )}
        {route.page === 'checklist' && (
          <Checklist onStory={(s, open) => playStory(s, open)} onOpen={(v) => go(v === 'engine' ? `/d/${DEFAULT_DEVICE}/engine/shaft.rpm` : `/d/${DEFAULT_DEVICE}`)} />
        )}
        {live && showPair && PREVIEW && (
          <div className="banner" role="note">A live phone or webcam streams its own sensors to the engine on your computer, so it
            is not in this preview. <a href={repoUrl()}>Run Understudy locally</a> and choose this device, or play a guided story from the start page.</div>
        )}
        {live && showPair && !PREVIEW && (
          <PhonePair key={device} device={device!} calibrated={calibrated} onCalibrated={onCalibrated}
            onStart={(code) => { setPairOpen(false); void begin({ device: device!, link: code }).then(() => go(`/d/${device}`)) }} />
        )}
        {live && !showPair && streamError === SESSION_GONE && (
          <div className="banner" role="alert">The server no longer has this session: it was restarted, or the session
            was left unwatched for 10 minutes.{' '}
            {session && !session.device.endsWith('-live')
              ? <button className="btn" onClick={() => void begin({ device: session.device })}>Start a new session</button>
              : 'Pair the phone again to continue.'}</div>
        )}
        {live && !showPair && streamError && streamError !== SESSION_GONE && (
          <div className="banner" role="alert">This session stopped because of an error: {streamError}. Open the device again to
            start a new session; the server log has the details.</div>
        )}
        {live && !showPair && (err ? <p className="empty err">{err}</p>
          : !session || !tick || !profile ? <p className="empty">Starting the engine…</p>
            : route.page === 'console'
              ? <Console sid={session.session_id} profile={profile} tick={tick} history={history.current} events={events.current}
                readonly={session.kind === 'replay'} onOpen={(q) => go(`/d/${route.device}/engine/${q}`)} />
              : <EngineView profile={profile} tick={tick} quantity={route.q || firstQ}
                onPick={(q) => go(`/d/${route.device}/engine/${q}`)} />)}
        {!live && <footer className="credit">Understudy · made by Aryan, Sharda University · SNH’26</footer>}
      </div>

      {here && askOpen && session && (
        <AskPanel sid={session.session_id} device={session.device} onClose={() => setAskOpen(false)} />
      )}
      {here && story && session && session.session_id !== endedStory && (
        <Narration story={story} follow={follow} onFollow={setFollow}
          onNext={() => { void api.storyNext(session.session_id).catch(() => {}) }}
          onAuto={(auto) => { void api.storyHold(session.session_id, !auto).catch(() => {}) }}
          onEnd={() => { setEndedStory(session.session_id); void begin({ device: session.device }) }}
          onRestart={() => playStory(story.id)} />
      )}
    </>
  )
}
