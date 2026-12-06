import { useEffect, useRef } from 'react'
import { api } from '../api'
import { num } from '../format'
import type { Estimate, Tick } from '../types'

/** First-person view of the glasses twin: the frame the camera delivered to the engine this tick (after any injected
 * fault), with a HUD that only shows what the engine concluded, labelled by provenance. No words are ever captioned:
 * the twin's voice has none, and an inferred "speaking" must never become invented text. */
export function GlassesView({ sid, tick, readonly }: { sid: string; tick: Tick; readonly: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const drag = useRef<{ x: number; t: number } | null>(null)
  const v = tick.view

  useEffect(() => {
    const c = canvas.current
    if (!c || !v) return
    const bin = atob(v.gray_b64)
    const img = new ImageData(v.w, v.h)
    for (let i = 0; i < bin.length; i++) {
      const g = bin.charCodeAt(i)
      img.data[i * 4] = g; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = g; img.data[i * 4 + 3] = 255
    }
    c.width = v.w
    c.height = v.h
    c.getContext('2d')?.putImageData(img, 0, 0)
  }, [v])

  const est = (q: string): Estimate | undefined => tick.estimates.find((e) => e.quantity === q)
  const speech = est('speech.activity')
  const visible = est('partner.visible')
  const turn = est('head.turn_rate')
  const cam = tick.health.find((h) => h.sensor === 'cam')
  const mics = tick.health.find((h) => h.sensor === 'mics')
  const speaking = (speech?.value ?? 0) > 0.3
  const inferredSpeech = speech?.provenance === 'AI_INFERRED'

  const turnHead = (rate: number, seconds = 0.6) => {
    if (!readonly) void api.control(sid, rate, seconds).catch(() => undefined)
  }

  return (
    <section className="fpv" aria-label="Glasses camera view">
      <div
        className="fpv-frame"
        onPointerDown={(e) => { drag.current = { x: e.clientX, t: performance.now() }; (e.target as Element).setPointerCapture(e.pointerId) }}
        onPointerUp={(e) => {
          const d = drag.current
          drag.current = null
          if (!d) return
          const dx = e.clientX - d.x
          if (Math.abs(dx) > 12) turnHead(Math.max(-120, Math.min(120, -dx * 0.6)), 0.8)   // drag left = look right
        }}
        tabIndex={0}
        onKeyDown={(e) => { if (e.key === 'ArrowLeft') turnHead(-60); if (e.key === 'ArrowRight') turnHead(60) }}
      >
        {v ? <canvas ref={canvas} aria-hidden="true" /> : <div className="fpv-nosignal">NO SIGNAL</div>}
        <div className="hud">
          <div className="hud-row">
            <span className={`hud-chip ${inferredSpeech ? 'ai' : speaking ? 'obs' : ''}`}>
              {inferredSpeech
                ? (speaking ? 'Probably speaking · can’t hear' : 'Probably quiet · can’t hear')
                : speaking ? 'Speaking' : 'Quiet'}
            </span>
            <span className={`hud-chip ${visible?.provenance === 'AI_INFERRED' ? 'ai' : 'obs'}`}>
              {(visible?.value ?? 0) > 0.5 ? 'Partner in view' : 'Partner not in view'}
              {visible?.provenance === 'AI_INFERRED' ? ' · inferred' : ''}
            </span>
          </div>
          {inferredSpeech && (
            <div className="hud-note">Mics unavailable ({mics?.reason ?? mics?.state}). Lip motion suggests speech;
              no captions are shown because nothing was heard.</div>
          )}
          {cam && cam.state === 'FAILED' && (
            <div className="hud-note warn">Camera {cam.reason === 'BLOCKED' ? 'covered' : cam.reason?.toLowerCase()} · view is
              {visible?.provenance === 'AI_INFERRED' ? ' reconstructed from the microphones and IMU' : ' unavailable'}</div>
          )}
          <div className="hud-bottom mono">
            turn {num(turn?.value)} °/s{turn?.provenance === 'AI_INFERRED' ? ' (from camera)' : ''}
          </div>
        </div>
      </div>
      <div className="fpv-ctl">
        <button className="btn" disabled={readonly} onClick={() => turnHead(-60)} aria-label="Turn head left">◀ Look left</button>
        <span className="faint" style={{ fontSize: 13 }}>Drag the view or use ← → to turn the wearer’s head</span>
        <button className="btn" disabled={readonly} onClick={() => turnHead(60)} aria-label="Turn head right">Look right ▶</button>
      </div>
    </section>
  )
}
