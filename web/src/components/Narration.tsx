import { useEffect, useState } from 'react'
import { PREVIEW } from '../preview'
import type { StoryState } from '../types'

interface Props {
  story: StoryState
  follow: boolean
  onFollow: (v: boolean) => void
  onNext: () => void
  onAuto: (auto: boolean) => void
  onEnd: () => void
  onRestart: () => void
}

/** Story narration, docked at the bottom. In step-by-step mode the story stops (clock and all) at the end of each
 *  chapter until Next; in auto mode it moves on by itself. */
export function Narration({ story, follow, onFollow, onNext, onAuto, onEnd, onRestart }: Props) {
  const [leaving, setLeaving] = useState(false)
  const ch = story.chapter
  const auto = story.hold === false
  const pct = story.done ? 100 : Math.min(100, ((story.index + 1) / story.count) * 100)
  const last = story.index + 1 >= story.count
  const wait = story.next_at === null ? 0 : Math.max(0, story.next_at - story.elapsed)

  // Right arrow = Next, when the story is waiting (and the user is not typing somewhere).
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement
      if (e.key === 'ArrowRight' && story.ready && !/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) onNext()
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [story.ready, onNext])

  const end = () => {
    setLeaving(true)
    window.setTimeout(onEnd, 260)   // let the bar slide away first
  }

  let status: string
  if (story.done) status = 'finished'
  else if (story.ready) status = `chapter ${story.index + 1} / ${story.count} · press Next`
  else if (last) status = `chapter ${story.index + 1} / ${story.count} · last chapter`
  else status = `chapter ${story.index + 1} / ${story.count} · ${auto ? 'next' : 'Next'} in\u00a0${wait.toFixed(0)}\u00a0s`

  // The preview replays a recording, which moves on by itself: no Next button, no auto-advance switch.
  if (PREVIEW && !story.done) status += ' · recorded run, plays by itself'

  return (
    <aside className={`narr ${leaving ? 'leaving' : ''}`} aria-live="polite" aria-label="Story narration">
      <div className="narr-in">
        <div className="narr-meta">
          <span className="eyebrow">Story · {story.title}</span>
          <span className="mono faint" style={{ fontSize: 12 }}>{status}</span>
          {!PREVIEW && (
            <label className="check small" title="Move on by itself instead of stopping after each chapter">
              <input type="checkbox" checked={auto} onChange={(e) => onAuto(e.target.checked)} />
              Auto-advance
            </label>
          )}
          <label className="check small" title="Open the page each chapter talks about">
            <input type="checkbox" checked={follow} onChange={(e) => onFollow(e.target.checked)} />
            Follow the story
          </label>
        </div>
        <div className="narr-body">
          <h3>{ch ? ch.title : 'Starting…'}</h3>
          <p>{ch ? ch.text : ''}</p>
        </div>
        <div className="narr-acts">
          {!PREVIEW && !last && !story.done && (
            <button className={`btn ${story.ready ? 'solid pulse' : ''}`} onClick={onNext} disabled={!story.ready}
              title={story.ready ? 'Next chapter (→ key)' : 'The engine needs a few more seconds to do what the next chapter describes'}>
              Next chapter →
            </button>
          )}
          <div className="narr-small">
            <button className="btn" onClick={onRestart}>Restart</button>
            <button className="btn" onClick={end}>End story</button>
          </div>
        </div>
      </div>
      <div className="narr-prog"><i style={{ width: `${pct}%` }} /></div>
    </aside>
  )
}
