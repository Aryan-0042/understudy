import { useId } from 'react'
import type { Provenance, Tick } from '../types'

const W = 240
const H = 46
const COLOR: Record<Provenance, string> = {
  OBSERVED: 'var(--obs)', DEGRADED: 'var(--deg)', STALE: 'var(--stale)', AI_INFERRED: 'var(--ai)',
}

interface Pt { v: number; lo: number; hi: number; p: Provenance; a?: number }

/** Value line coloured by provenance, plus the 90% interval band where one exists.
 *  While a fault is injected, a thin neutral line shows what the sensor really measured (hidden from the engine). */
export function Spark({ history, quantity, len = 240 }: { history: Tick[]; quantity: string; len?: number }) {
  const clip = useId()
  const pts: (Pt | null)[] = history.slice(-len).map((t) => {
    const e = t.estimates.find((x) => x.quantity === quantity)
    if (!e || e.value === null) return null
    return { v: e.value, lo: e.interval[0] ?? e.value, hi: e.interval[1] ?? e.value, p: e.provenance, a: t.actual?.[quantity] }
  })
  const vals = pts.filter((x): x is Pt => x !== null)
  if (vals.length < 2) return <svg className="spark" viewBox={`0 0 ${W} ${H}`} aria-hidden="true" />

  // Scale to the values, not to the bands: a wide prior band would flatten the line to nothing.
  const all = vals.flatMap((x) => (x.a === undefined ? [x.v] : [x.v, x.a]))
  let mn = Math.min(...all)
  let mx = Math.max(...all)
  const span = mx - mn || Math.abs(mx) * 0.02 || 1
  mn -= span * 0.35
  mx += span * 0.35
  const n = pts.length
  // Fill the width early in a session (min 10 s window), then scroll once the full window is reached.
  const span_n = Math.max(40, n)
  const x = (i: number) => ((i + (span_n - n)) / (span_n - 1)) * W
  const y = (v: number) => H - 3 - ((v - mn) / (mx - mn)) * (H - 6)

  const band: string[] = []
  const segs: { p: Provenance; d: string }[] = []
  let cur: { p: Provenance; d: string } | null = null
  pts.forEach((pt, i) => {
    if (!pt) {
      cur = null
      return
    }
    if (!cur || cur.p !== pt.p) {
      // start a new segment, joined to the previous point so the line stays continuous
      const prev = i > 0 ? pts[i - 1] : null
      cur = { p: pt.p, d: prev ? `M${x(i - 1).toFixed(1)},${y(prev.v).toFixed(1)}L` : 'M' }
      cur.d += `${x(i).toFixed(1)},${y(pt.v).toFixed(1)}`
      segs.push(cur)
    } else {
      cur.d += `L${x(i).toFixed(1)},${y(pt.v).toFixed(1)}`
    }
  })
  // band: one closed polygon per run of points that have a real interval
  let run: number[] = []
  const flush = () => {
    if (run.length > 1) {
      const top = run.map((i) => `${x(i).toFixed(1)},${y((pts[i] as Pt).hi).toFixed(1)}`)
      const bot = run.slice().reverse().map((i) => `${x(i).toFixed(1)},${y((pts[i] as Pt).lo).toFixed(1)}`)
      band.push(`M${top.join('L')}L${bot.join('L')}Z`)
    }
    run = []
  }
  pts.forEach((pt, i) => (pt && pt.hi > pt.lo ? run.push(i) : flush()))
  flush()
  // actual reading: one path per run of ticks that carry it
  const actual: string[] = []
  let ad = ''
  pts.forEach((pt, i) => {
    if (pt && pt.a !== undefined) ad += `${ad ? 'L' : 'M'}${x(i).toFixed(1)},${y(pt.a).toFixed(1)}`
    else if (ad) { actual.push(ad); ad = '' }
  })
  if (ad) actual.push(ad)

  return (
    <svg className="spark" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <clipPath id={clip}><rect width={W} height={H} /></clipPath>
      </defs>
      <g clipPath={`url(#${clip})`}>
        {band.map((d, i) => <path key={i} d={d} fill="var(--ai)" opacity={0.14} />)}
        {segs.map((s, i) => (
          <path key={i} d={s.d} fill="none" stroke={COLOR[s.p]} strokeWidth={1.6} vectorEffect="non-scaling-stroke"
            strokeDasharray={s.p === 'AI_INFERRED' ? '4 3' : s.p === 'STALE' ? '1 3' : undefined} />
        ))}
        {actual.map((d, i) => (
          <path key={`a${i}`} d={d} fill="none" stroke="var(--fg)" strokeWidth={1.1} opacity={0.75} vectorEffect="non-scaling-stroke" />
        ))}
      </g>
    </svg>
  )
}
