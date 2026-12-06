import { useEffect, useRef, useState } from 'react'
import { ThemeToggle } from '../components/ThemeToggle'
import { Wordmark } from '../components/Wordmark'
import { PROV, REASON_TEXT, STATE_CLS, num } from '../format'
import { type LinkStatusMsg, PhoneSender, type SenderStats } from '../phone/sender'

const SENSOR_NAME: Record<string, string> = { cam: 'Camera', imu: 'Motion (gyro + accel)', mics: 'Microphone', face: 'Face tracker' }

/** Opened on the phone (#/phone/<code>), or on this computer with face tracking (#/phone/<code>/face). Streams the
 * device's own sensors to the Understudy server and shows what the engine currently concludes about them. */
export function PhonePage({ code, face = false }: { code: string; face?: boolean }) {
  const video = useRef<HTMLVideoElement>(null)
  const sender = useRef<PhoneSender | null>(null)
  const [stats, setStats] = useState<SenderStats | null>(null)
  const [status, setStatus] = useState<LinkStatusMsg | null>(null)
  const secure = window.isSecureContext

  useEffect(() => () => sender.current?.stop(), [])

  const start = async () => {
    const s = new PhoneSender(code.toUpperCase(), setStats, setStatus, face)
    sender.current = s
    if (video.current) await s.start(video.current)
  }
  const stop = () => { sender.current?.stop(); sender.current = null; setStatus(null) }
  const running = stats !== null && stats.ws !== 'closed'
  const v = status?.verdict

  return (
    <div className="phone-page">
      <header className="phone-head">
        <Wordmark onClick={() => undefined} />
        <span style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
          <span className="mono faint">pairing {code.toUpperCase()}</span>
          <ThemeToggle />
        </span>
      </header>

      {!secure && (
        <p className="banner" role="alert">This page is not on a secure (https) address, so the browser will not share
          the camera, microphone or motion sensors. Open the https link from the computer’s pairing card, or use USB
          (adb reverse) and http://localhost.</p>
      )}

      {!running && (
        <section className="phone-intro">
          <h1>{face ? 'Stream your webcam, face tracker and microphone' : 'Stream this phone’s sensors'}</h1>
          <p>{face ? 'The webcam picture, a face tracker running in this browser (MediaPipe) and the microphone'
            : 'Camera, microphone and motion sensors'} go to the Understudy server
            (<span className="mono">{location.host}</span>) and nowhere else. They are kept in memory only, unless you
            calibrate or save a tape.</p>
          <button className="btn solid big" onClick={() => void start()}>Start streaming</button>
          {stats?.error && <p className="err">{stats.error}</p>}
          <p className="faint">{face
            ? 'Sit in front of the camera as you will during the demo. The face tracker needs a one-time download of its model (about 4 MB).'
            : 'Hold the phone like a camera, in the same way each time. Keep this screen open: if the phone sleeps, the stream stops and the engine will report it.'}</p>
        </section>
      )}

      <section className="phone-live" hidden={!running}>
        <div className="phone-preview">
          <video ref={video} playsInline muted />
          <span className={`hud-chip ${stats?.ws === 'open' ? 'obs' : ''}`}>{stats?.ws === 'open' ? '● streaming' : stats?.ws ?? ''}</span>
        </div>
        <div className="phone-tiles">
          <Tile name="Camera" ok={stats?.camera === 'yes'} sent={stats?.cam ?? 0} rate={status?.sensors.cam?.rate} unit="fps"
            note={stats?.camera === 'denied' ? 'permission refused' : undefined} />
          {face
            ? <Tile name="Face tracker" ok={stats?.tracker === 'yes'} sent={stats?.face ?? 0} rate={status?.sensors.face?.rate} unit="Hz"
              note={stats?.tracker === 'loading' ? 'loading the model…' : stats?.tracker === 'error' ? 'could not load' : undefined} />
            : <Tile name="Motion" ok={stats?.motion === 'yes'} sent={stats?.imu ?? 0} rate={status?.sensors.imu?.rate} unit="Hz"
              note={stats?.motion === 'none' ? 'no motion sensor on this device' : stats?.motion === 'denied' ? 'permission refused' : undefined} />}
          <Tile name="Microphone" ok={stats?.microphone === 'yes'} sent={stats?.mic ?? 0} rate={status?.sensors.mics?.rate}
            unit="Hz" note={stats?.microphone === 'denied' ? 'permission refused' : undefined} />
        </div>

        <div className="phone-verdict">
          <h2><span className="eyebrow">What the engine says about this phone</span></h2>
          {!v && <p className="faint">{status && status.subscribers === 0
            ? 'Streaming. Start a live session (or calibration) on the computer to see the engine’s verdict here.'
            : 'Waiting for the engine…'}</p>}
          {v && (
            <>
              <ul className="phone-health">
                {v.health.map((h) => (
                  <li key={h.sensor}>
                    <span className={`pill state ${STATE_CLS[h.state as keyof typeof STATE_CLS] ?? ''}`}>{h.state}</span>
                    <span>{SENSOR_NAME[h.sensor] ?? h.sensor}{h.reason ? ` · ${REASON_TEXT[h.reason] ?? h.reason.toLowerCase()}` : ''}</span>
                  </li>
                ))}
              </ul>
              <ul className="phone-est">
                {v.estimates.map((e) => (
                  <li key={e.quantity}>
                    <span className="mono">{e.quantity}</span>
                    <span className="tnum">{num(e.value)} <small>{e.unit}</small></span>
                    <span className={`prov ${PROV[e.provenance as keyof typeof PROV]?.cls ?? ''}`}>{PROV[e.provenance as keyof typeof PROV]?.label ?? e.provenance}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
          <p className="faint">{face
            ? 'Try it: mute the microphone while you talk. The engine should mark it failed and infer that you are speaking from your lips, labelled AI-inferred, without inventing any words.'
            : 'Try it: put a finger over the camera. The engine should mark the camera failed and work out view motion from the gyro, labelled AI-inferred.'}</p>
          {face && running && (
            <button className={`btn big ${stats?.micMuted ? 'danger' : ''}`} onClick={() => sender.current?.setMicMuted(!stats?.micMuted)}>
              {stats?.micMuted ? 'Unmute microphone' : 'Mute microphone'}</button>
          )}
        </div>
        {(stats?.dropped ?? 0) > 0 && <p className="faint">{stats!.dropped} camera frames skipped on a slow connection.</p>}
        <button className="btn big" onClick={stop}>Stop streaming</button>
      </section>
    </div>
  )
}

function Tile({ name, ok, sent, rate, unit, note }: { name: string; ok: boolean; sent: number; rate?: number | null; unit: string; note?: string }) {
  return (
    <div className={`phone-tile ${ok ? 'ok' : ''}`}>
      <div className="label">{name}</div>
      <div className="tnum val">{rate ? `${rate >= 1000 ? (rate / 1000).toFixed(1) + ' k' : rate.toFixed(0)} ${unit}` : '–'}</div>
      <div className="faint">{note ?? `${sent} packets sent`}</div>
    </div>
  )
}
