import type { Estimate, Tick } from '../types'
import { GrayFrame } from './PhoneView'

/** The webcam device: the frame the engine received, and what it concludes about the person in front of it. Like the
 * glasses, it never captions words: an inferred "speaking" comes from lip motion, and nothing was heard. */
export function FaceView({ tick }: { tick: Tick }) {
  const est = (q: string): Estimate | undefined => tick.estimates.find((e) => e.quantity === q)
  const speech = est('speech.activity')
  const seen = est('person.visible')
  const mics = tick.health.find((h) => h.sensor === 'mics')
  const cam = tick.health.find((h) => h.sensor === 'cam')
  const speaking = (speech?.value ?? 0) > 0.3
  const aiSpeech = speech?.provenance === 'AI_INFERRED'
  const aiSeen = seen?.provenance === 'AI_INFERRED'
  return (
    <section className="fpv" aria-label="Webcam view">
      <div className="fpv-frame phone">
        {tick.view ? <GrayFrame view={tick.view} /> : <div className="fpv-nosignal">NO SIGNAL</div>}
        <div className="hud">
          <div className="hud-row">
            <span className="hud-chip obs">LIVE · webcam</span>
            <span className={`hud-chip ${aiSpeech ? 'ai' : speaking ? 'obs' : ''}`}>
              {aiSpeech ? (speaking ? 'Probably speaking · can’t hear' : 'Probably quiet · can’t hear') : speaking ? 'Speaking' : 'Quiet'}
            </span>
            <span className={`hud-chip ${aiSeen ? 'ai' : 'obs'}`}>
              {(seen?.value ?? 0) > 0.5 ? 'Someone in view' : 'Nobody in view'}{aiSeen ? ' · inferred' : ''}
            </span>
          </div>
          {aiSpeech && <div className="hud-note">Microphone unavailable ({mics?.reason ?? mics?.state}). Lip motion suggests
            speech; no captions, because nothing was heard.</div>}
          {cam?.state === 'FAILED' && <div className="hud-note warn">Camera {cam.reason === 'BLOCKED' ? 'covered' : cam.reason?.toLowerCase()}:
            {aiSeen ? ' whether someone is there is inferred from the voice.' : ' no picture.'}</div>}
        </div>
      </div>
    </section>
  )
}
