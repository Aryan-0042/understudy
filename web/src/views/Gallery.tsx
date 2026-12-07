import { useEffect, useState } from 'react'
import { api } from '../api'
import { CAPABILITIES } from '../capabilities'

import type { DeviceInfo, StoryInfo } from '../types'

const ABOUT: Record<string, string> = {
  'pump-motor-twin': 'A pump driven by a 4-pole motor, with seven sensors: tachometer, two accelerometers, a microphone, a current clamp, a bearing RTD and a thermal camera. The physics follows the parts’ datasheets.',
  'ar-glasses-twin': 'Glasses on a wearer talking with someone in a café: head camera, IMU and a 5-mic array. Cover the mics and the glasses still know someone is talking (from their lips) without inventing words. Drag to turn the wearer’s head.',
  'phone-live': 'Your own phone, live: camera, gyro and microphone, streamed from its browser to this computer. Calibrate once (it measures which way the gyro points and the lens), then cover the camera or break the gyro and watch the engine take over.',
  'webcam-live': 'You, live, through this computer’s webcam and microphone, with a face tracker in the browser. Calibrate once on yourself, then mute the mic while you talk: the engine infers you are speaking from your lips, and says it is guessing.',
  'skab-pump': 'Real recordings from the Skoltech water-circulation testbed (SKAB, GPL-3.0): two accelerometers, current, pressure, two temperatures, voltage and flow at 1 Hz. The console replays recordings the models never saw.',
}

const PLANNED: { title: string; text: string; tag: string }[] = []

interface Props {
  onOpen: (device: string) => void
  onReadiness: (device: string) => void
  onStory: (story: StoryInfo) => void
  onChecklist: () => void
  onAbout: () => void
}

export function Gallery({ onOpen, onReadiness, onStory, onChecklist, onAbout }: Props) {
  const [devs, setDevs] = useState<DeviceInfo[] | null>(null)
  const [stories, setStories] = useState<StoryInfo[]>([])
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    api.devices().then(setDevs).catch((e) => setErr(String(e)))
    api.stories().then(setStories).catch(() => setStories([]))
  }, [])

  return (
    <main className="gallery">
      <section className="hero">
        <div className="name">
          <span className="tag">SNH-AI-04 · SenseFusion</span>
          <h1 className="display">Understudy</h1>
        </div>
        <div>
          <p className="sub">The missing-sensor engine</p>
          <div className="motto">Detect. Infer. Never pretend.</div>
        </div>
        <div>
          <p className="lede">When a sensor fails, Understudy <b>notices on its own</b>, works out what it would have said
            from the sensors still working, gives a <b>calibrated 90% range</b>, and <b>never shows an estimate as a
            measurement</b>. When the sensor comes back, it has to earn trust again.</p>
          <div className="acts">
            <button className="btn solid hero-btn" disabled={!stories.length} onClick={() => stories[0] && onStory(stories[0])}>
              Play a one-minute story →</button>
            <button className="btn hero-btn ghost" onClick={onAbout}>How it works, and the evidence →</button>
          </div>
          <div className="note">One engine · every device is a profile file · {devs ? devs.length : '…'} devices below</div>
        </div>
      </section>
      {err && <p className="err">API not reachable ({err}). Start it with: uv run uvicorn server.app:app --port 8000</p>}
      <div className="sechead">
        <div><div className="eyebrow hot">Devices</div><h2 className="display">Pick a device</h2></div>
        <p className="lede" style={{ margin: 0, maxWidth: 520 }}>Simulated twins, real recordings, and your own phone or webcam, live.
          Every screen says which.</p>
      </div>
      <div className="devgrid">
        {(devs ?? []).map((d) => (
          <article key={d.id} className="dev">
            <div className="eyebrow">{d.source}</div>
            <h3>{d.title}</h3>
            <p>{ABOUT[d.id] ?? d.title}</p>
            <div className="foot">
              <span className="faint mono" style={{ fontSize: 12 }}
                title={!d.trained && d.source === 'REAL DATA' ? 'uv run python scripts/get_skab.py && uv run python -W ignore -m understudy.onboard skab' : undefined}>
                {d.trained ? `${d.profile.sensors.length} sensors · model trained`
                  : d.source === 'LIVE' ? `${d.profile.sensors.length} sensors · calibrate on first use`
                  : d.source === 'REAL DATA' ? 'optional · data not bundled (GPL-3.0) · see README to download' : 'not trained yet'}</span>
              <span style={{ display: 'flex', gap: 6 }}>
                {d.readiness && <button className="btn" onClick={() => onReadiness(d.id)}>Readiness</button>}
                <button className="btn solid" disabled={!d.trained && d.source !== 'LIVE'} onClick={() => onOpen(d.id)}>{d.id === 'webcam-live' ? 'Start webcam' : d.source === 'LIVE' ? 'Pair a phone' : 'Open console'}</button>
              </span>
            </div>
          </article>
        ))}
        {PLANNED.map((p) => (
          <article key={p.title} className="dev soon">
            <div className="eyebrow">{p.tag}</div>
            <h3>{p.title}</h3>
            <p>{p.text}</p>
          </article>
        ))}
      </div>
      {stories.length > 0 && (
        <section>
          <div className="sechead">
            <div><div className="eyebrow hot">Guided stories · about a minute each</div><h2 className="display">Watch it work</h2>
              <p className="faint" style={{ fontSize: 13, margin: '6px 0 0' }}>Each story pauses after every chapter until you press Next.
                C1–C6 are the challenge’s six required capabilities it shows (hover for the name; full list in the checklist).</p></div>
            <button className="btn" onClick={onChecklist}>SNH-AI-04 checklist →</button>
          </div>
          <ol className="stories">
            {stories.map((s, i) => (
              <li key={s.id}>
                <span className="n mono">{String(i + 1).padStart(2, '0')}</span>
                <div>
                  <h3>{s.title}</h3>
                  <p>{s.summary}</p>
                  <div className="caps">
                    {s.capabilities.map((c) => {
                      const name = CAPABILITIES.find((r) => r.id === String(c))?.official ?? ''
                      return <span key={c} className="cap mono" title={`Required capability C${c}: ${name}`}>C{c}</span>
                    })}
                    <span className="faint mono" style={{ fontSize: 12 }}>{Math.round(s.duration_s)} s · {s.chapters} chapters</span>
                    <button className="btn solid" onClick={() => onStory(s)}>Play</button>
                  </div>
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}
      <div className="legend" aria-label="Legend">
        <span><span className="prov p-obs">Observed</span> measured by a healthy sensor</span>
        <span><span className="prov p-deg">Degraded</span> measured, sensor partly trusted</span>
        <span><span className="prov p-stale">Stale</span> last value, held under 1 s</span>
        <span><span className="prov p-ai">AI-inferred</span> estimated, with a 90% range</span>
      </div>
    </main>
  )
}
