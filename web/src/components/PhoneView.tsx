import { useEffect, useRef } from 'react'
import { num } from '../format'
import type { Estimate, Tick } from '../types'

/** Draws the grayscale frame the camera delivered to the engine this tick (after any injected fault). */
export function GrayFrame({ view }: { view: NonNullable<Tick['view']> }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const bin = atob(view.gray_b64)
    const img = new ImageData(view.w, view.h)
    for (let i = 0; i < bin.length; i++) {
      const g = bin.charCodeAt(i)
      img.data[i * 4] = g; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = g; img.data[i * 4 + 3] = 255
    }
    c.width = view.w
    c.height = view.h
    c.getContext('2d')?.putImageData(img, 0, 0)
  }, [view])
  return <canvas ref={canvas} aria-hidden="true" />
}

/** The live phone's camera as the engine received it, with the turn-rate cross-check spelled out. */
export function PhoneView({ tick }: { tick: Tick }) {
  const est = (q: string): Estimate | undefined => tick.estimates.find((e) => e.quantity === q)
  const turn = est('device.turn_rate')
  const view = est('view.motion')
  const cam = tick.health.find((h) => h.sensor === 'cam')
  const imu = tick.health.find((h) => h.sensor === 'imu')
  const ai = (e?: Estimate) => e?.provenance === 'AI_INFERRED'
  return (
    <section className="fpv" aria-label="Phone camera view">
      <div className="fpv-frame phone">
        {tick.view ? <GrayFrame view={tick.view} /> : <div className="fpv-nosignal">NO SIGNAL</div>}
        <div className="hud">
          <div className="hud-row">
            <span className="hud-chip obs">LIVE · phone</span>
            {cam && cam.state !== 'HEALTHY' && <span className="hud-chip ai">camera {cam.state.toLowerCase()}{cam.reason ? ` · ${cam.reason.toLowerCase()}` : ''}</span>}
            {imu && imu.state !== 'HEALTHY' && <span className="hud-chip ai">gyro {imu.state.toLowerCase()}{imu.reason ? ` · ${imu.reason.toLowerCase()}` : ''}</span>}
          </div>
          {ai(view) && <div className="hud-note warn">Camera unavailable: view motion is worked out from the gyro.</div>}
          {ai(turn) && <div className="hud-note warn">Gyro unavailable: turn rate is worked out from the camera’s optical flow.</div>}
          <div className="hud-bottom mono">
            gyro {num(turn?.value)} °/s{ai(turn) ? ' (inferred)' : ''} · camera {num(view?.value)} °/s{ai(view) ? ' (inferred)' : ''}
          </div>
        </div>
      </div>
      <p className="faint" style={{ fontSize: 13, margin: '6px 0 0' }}>
        Two independent witnesses of the same turn: the gyro’s rotation rate and the camera’s optical flow. When one
        fails, the other stands in; when they disagree with nothing else to ask, the engine says it cannot tell which.</p>
    </section>
  )
}
