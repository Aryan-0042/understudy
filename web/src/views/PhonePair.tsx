import QRCode from 'qrcode'
import { useEffect, useState } from 'react'
import { api } from '../api'
import type { CalibrationState, LinkInfo, LinkStatus } from '../types'

const STORE = 'understudy.phone-link'
const SENSORS: Record<string, [string, string, string][]> = {
  'phone-live': [['cam', 'Camera', 'fps'], ['imu', 'Motion', 'Hz'], ['mics', 'Microphone', 'Hz']],
  'webcam-live': [['cam', 'Webcam', 'fps'], ['face', 'Face tracker', 'Hz'], ['mics', 'Microphone', 'Hz']],
}

function remembered(): LinkInfo | null {
  try { const s = sessionStorage.getItem(STORE); return s ? JSON.parse(s) as LinkInfo : null } catch { return null }
}

/** Desktop side of a live device: pair (code + QR), watch the stream arrive, calibrate once, then start the session.
 * The phone streams from its own browser; the webcam device streams from this computer's browser with face tracking. */
export function PhonePair({ device, calibrated, onStart, onCalibrated }: {
  device: string
  calibrated: boolean
  onStart: (code: string) => void
  onCalibrated: () => void
}) {
  const [link, setLink] = useState<LinkInfo | null>(remembered)
  const sensors = SENSORS[device] ?? SENSORS['phone-live']
  const webcam = device === 'webcam-live'
  const [st, setSt] = useState<LinkStatus | null>(null)
  const [cal, setCal] = useState<CalibrationState | null>(null)
  const [qr, setQr] = useState<string>('')
  const [err, setErr] = useState<string | null>(null)
  const [secs, setSecs] = useState(90)

  const pair = async () => {
    setErr(null)
    try {
      const l = await api.createLink()
      setLink(l)
      try { sessionStorage.setItem(STORE, JSON.stringify(l)) } catch { /* fine without */ }
    } catch (e) { setErr(String(e)) }
  }

  // link status, once a second; a server restart forgets codes, so pair again
  useEffect(() => {
    if (!link) return
    let stop = false
    const poll = async () => {
      try { const s = await api.linkStatus(link.code); if (!stop) setSt(s) } catch {
        if (!stop) { setLink(null); setSt(null); try { sessionStorage.removeItem(STORE) } catch { /* */ } }
      }
    }
    void poll()
    const id = window.setInterval(poll, 1000)
    return () => { stop = true; window.clearInterval(id) }
  }, [link])

  const url = link ? (link.urls[0] ?? link.usb_url) : ''
  useEffect(() => {
    if (!url) return
    QRCode.toString(url, { type: 'svg', margin: 1, errorCorrectionLevel: 'M', color: { dark: '#1A1A18', light: '#FBFAF6' } })
      .then(setQr).catch(() => setQr(''))
  }, [url])

  // calibration job
  useEffect(() => {
    let stop = false
    const poll = async () => {
      try {
        const c = await api.calibration(device)
        if (stop) return
        setCal(c)
        if (c.state === 'done') onCalibrated()
      } catch { /* server busy */ }
    }
    void poll()
    const id = window.setInterval(poll, 1000)
    return () => { stop = true; window.clearInterval(id) }
  }, [onCalibrated, device])

  const streaming = !!st?.connected && sensors.some(([k]) => st.sensors[k]?.live)
  const busy = cal?.state === 'recording' || cal?.state === 'fitting'
  const rep = cal?.report

  const calibrate = async () => {
    if (!link) return
    setErr(null)
    try { setCal(await api.calibrate(link.code, secs, device)) } catch (e) { setErr(String(e)) }
  }

  return (
    <main className="pair">
      <section className="pair-step">
        <h2><span className="eyebrow">1 · {webcam ? 'Start the webcam page' : 'Pair a phone'}</span></h2>
        {!link ? (
          <>
            <p>{webcam
              ? 'This computer’s webcam and microphone stream to the engine, with a face tracker (MediaPipe) running in the browser. It opens in a second tab.'
              : 'The phone streams its camera, gyro and microphone to this computer. No app to install: it is a web page.'}</p>
            <button className="btn solid" onClick={() => void pair()}>{webcam ? 'Get a link' : 'Pair a phone'}</button>
          </>
        ) : webcam ? (
          <div className="pair-code">
            <div>
              <p>Open the webcam page in a new tab, press <b>Start streaming</b> and allow the camera and microphone.
                Keep that tab open (browsers slow down hidden tabs, so put it in its own window).</p>
              <a className="btn solid" href={`#/phone/${link.code}/face`} target="_blank" rel="noreferrer">Open the webcam page</a>{' '}
              <button className="btn" onClick={() => void pair()}>New link</button>
              <p className="faint">Without a webcam: <span className="mono">uv run python scripts/fake_phone.py {link.code} --webcam</span> streams
                twin data as if it were one.</p>
            </div>
          </div>
        ) : (
          <div className="pair-code">
            {qr && link.urls.length > 0 && <div className="qr" aria-label={`QR code for ${url}`} dangerouslySetInnerHTML={{ __html: qr }} />}
            <div>
              <div className="eyebrow">Pairing code</div>
              <div className="code mono">{link.code}</div>
              {link.urls.length > 0 ? (
                <>
                  <p>{link.hosted ? 'Scan the code, or open on the phone:' : 'Scan the code, or open on the phone (same Wi-Fi):'}</p>
                  {link.urls.map((u) => <div key={u} className="mono url">{u}</div>)}
                  {!link.hosted && <p className="faint">The browser warns about the certificate once: it is this computer’s own,
                    made by scripts/serve_live.py. Accept it to continue.</p>}
                </>
              ) : (
                <>
                  <div className="callout">
                    <p><b>Phone mode is off.</b> Phones only share their camera, motion sensors and microphone with
                      secure (https) pages, and this server is only reachable from this computer. Stop it (Ctrl+C) and
                      start it in phone mode, with the phone on the same Wi-Fi:</p>
                    <div className="mono url">powershell -ExecutionPolicy Bypass -File run.ps1 -Phone</div>
                    <div className="mono url">./run.sh --phone</div>
                    <p className="faint">A QR code for the phone appears here then.</p>
                  </div>
                  <p className="faint">Or by USB cable (Android): <span className="mono">adb reverse tcp:{link.http_port ?? 8000} tcp:{link.http_port ?? 8000}</span>,
                    then open <span className="mono">{link.usb_url}</span> on the phone.</p>
                </>
              )}
              <p className="faint">On this computer instead (webcam and mic, no gyro):{' '}
                <a href={`#/phone/${link.code}`} target="_blank" rel="noreferrer">open the phone page here</a>.
                Without a phone: <span className="mono">uv run python scripts/fake_phone.py {link.code}</span> streams
                twin data as if it were a phone.</p>
              <button className="btn" onClick={() => void pair()}>New code</button>
            </div>
          </div>
        )}
        {link && (
          <div className="pair-sensors">
            {sensors.map(([k, name, unit]) => {
              const s = st?.sensors[k]
              return (
                <div key={k} className={`phone-tile ${s?.live ? 'ok' : ''}`}>
                  <div className="label">{name}</div>
                  <div className="tnum val">{s?.live && s.rate ? `${s.rate >= 1000 ? (s.rate / 1000).toFixed(1) + ' k' : s.rate.toFixed(0)} ${unit}` : '–'}</div>
                  <div className="faint">{s?.live ? `${s.packets} packets` : s?.packets ? `silent for ${s.age_s} s` : 'waiting'}</div>
                </div>
              )
            })}
          </div>
        )}
        {st?.client?.ua && <p className="faint mono small">{st.client.ua}</p>}
      </section>

      <section className="pair-step">
        <h2><span className="eyebrow">2 · Calibrate {webcam ? 'on you' : 'this phone'} {calibrated && !busy ? '· done' : ''}</span></h2>
        {webcam ? (
          <>
            <p>The engine learns how your lips, your voice and the room relate, from a short recording of you. Nothing is
              assumed about faces or voices in general.</p>
            <ol className="pair-howto">
              <li>Sit as you will during the demo, face the camera.</li>
              <li>Talk for a while (read something aloud), then stay quiet for a while.</li>
              <li>Step out of view once for a few seconds.</li>
            </ol>
          </>
        ) : (
          <>
            <p>Every phone is different: which way its gyro axes point depends on how you hold it, and the camera’s field
              of view is unknown. A short recording measures both, and trains the cross-sensor models on this phone’s own
              data.</p>
            <ol className="pair-howto">
              <li>Hold the phone like a camera, the way you will during the demo.</li>
              <li>First 10 s: hold it still.</li>
              <li>Then pan slowly left and right a few times, tilt up and down, point at things with detail.</li>
              <li>Talk or play some sound; if you can, walk a few steps.</li>
            </ol>
          </>
        )}
        <div className="pair-row">
          <label>Length{' '}
            <select value={secs} onChange={(e) => setSecs(Number(e.target.value))} disabled={busy}>
              {[60, 90, 120, 180].map((s) => <option key={s} value={s}>{s} s</option>)}
            </select>
          </label>
          <button className="btn solid" disabled={!streaming || busy} onClick={() => void calibrate()}>
            {calibrated ? 'Recalibrate' : 'Record and calibrate'}</button>
          {!streaming && <span className="faint">Start streaming on the {webcam ? 'webcam page' : 'phone'} first.</span>}
        </div>
        {busy && cal && (
          <div className="pair-progress" role="status">
            <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.round((cal.state === 'fitting' ? 1 : cal.progress ?? 0) * 100)}%` }} /></div>
            <span>{cal.state === 'recording' ? `Recording ${cal.elapsed?.toFixed(0)} / ${cal.seconds} s · ${cal.message}` : cal.message}</span>
          </div>
        )}
        {cal?.state === 'failed' && <p className="err" role="alert">{cal.message}</p>}
        {rep && !busy && (
          <dl className="kv pair-report">
            {rep.axes && <>
              <dt>Turning axis</dt><dd>gyro axis {rep.axes.yaw_axis} ({rep.axes.yaw_sign > 0 ? '+' : '−'}), correlation with the camera {Math.abs(rep.axes.correlation[rep.axes.yaw_axis]).toFixed(3)}</dd>
              <dt>Camera field of view</dt><dd>{rep.axes.hfov_deg}° measured (started from {rep.axes.hfov_assumed_deg}°)</dd>
              <dt>Gyro vs camera residual</dt><dd>{rep.axes.residual_rms_dps} °/s RMS over {rep.axes.windows} windows</dd>
            </>}
            <dt>Recording</dt><dd>{rep.seconds_recorded} s · rows train {rep.rows.train}, calibrate {rep.rows.cal}, test {rep.rows.test}</dd>
            <dt>Conditions seen</dt><dd>{rep.states_used.join(', ')} (labelled by documented rules)</dd>
            <dt>Cross-checks kept</dt><dd>{Object.entries(rep.checks).map(([s, c]) => `${s}: ${c.length ? c.join(', ') : 'none'}`).join(' · ')}</dd>
            {rep.inferability_test_blocks.length > 0 && <>
              <dt>Stand-in quality (test blocks)</dt>
              <dd>{rep.inferability_test_blocks.map((r) => `${r.quantity} ${r.verdict}`).join(' · ')}</dd>
            </>}
          </dl>
        )}
      </section>

      <section className="pair-step">
        <h2><span className="eyebrow">3 · Go live</span></h2>
        <p>{webcam
          ? 'The engine runs on this computer and treats your webcam like any other device profile. Mute the microphone on the webcam page while you talk, or cover the camera, or use the Break buttons.'
          : 'The engine runs on this computer and treats the phone like any other device profile. Use the Break buttons to inject faults into the real stream, or cover the camera with a finger.'}</p>
        <button className="btn solid" disabled={!link || !calibrated || busy} onClick={() => link && onStart(link.code)}>Start live session</button>
        {!calibrated && <span className="faint"> Calibrate first.</span>}
        {err && <p className="err" role="alert">{err}</p>}
      </section>
    </main>
  )
}
