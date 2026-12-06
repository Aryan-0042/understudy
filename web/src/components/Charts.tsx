import { type ReactNode, useState } from 'react'

// Small SVG charts for the How-it-works page. One axis each, thin marks, recessive grid, hover details on every
// mark, and a "show the numbers" table under each chart. Colour is never the only cue: runs differ by marker shape
// and are labelled; pass / fail carries a symbol and a word.

const W = 640
const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`

function Tip({ text }: { text: string | null }) {
  return <div className="ch-tip" aria-live="polite">{text ?? 'Hover a mark for its numbers'}</div>
}

export function NumbersTable({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <details className="ch-table">
      <summary>Show the numbers</summary>
      <table>
        <thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody>
      </table>
    </details>
  )
}

export function Verdict({ pass }: { pass: boolean }) {
  return <span className={`vtag ${pass ? 'ok' : 'no'}`}>{pass ? '✓ pass' : '✗ fail'}</span>
}

export function Legend({ items }: { items: { label: string; mark: ReactNode }[] }) {
  return (
    <div className="ch-legend">
      {items.map((it) => <span key={it.label}><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">{it.mark}</svg>{it.label}</span>)}
    </div>
  )
}
export const RUN1_MARK = <circle cx="7" cy="7" r="4.5" fill="var(--surface)" stroke="var(--muted)" strokeWidth="2" />
export const RUN2_MARK = <rect x="2.5" y="2.5" width="9" height="9" fill="var(--fg)" />

// ---- point + 95% interval per hypothesis, two runs, with the pass threshold ----------------------------------
export interface CIRow { label: string; target: number; run1: { v: number; ci: [number, number] }; run2: { v: number; ci: [number, number] } }

export function CIPlot({ rows, lo = 0.4, hi = 1 }: { rows: CIRow[]; lo?: number; hi?: number }) {
  const [tip, setTip] = useState<string | null>(null)
  const W = 1000   // drawn wider than the half-width charts: it spans the page
  const L = 210, R = 24, rowH = 62, top = 22
  const H = top + rows.length * rowH + 26
  const x = (v: number) => L + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - L - R)
  const ticks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1].filter((t) => t >= lo && t <= hi)
  return (
    <figure className="chart">
      <Tip text={tip} />
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Benchmark hypotheses: result and 95% interval for each run, against the pass threshold">
        {ticks.map((t) => <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={top - 4} y2={H - 22} className="grid" />
          <text x={x(t)} y={H - 6} className="ax" textAnchor="middle">{pct(t)}</text>
        </g>)}
        {rows.map((r, i) => {
          const y = top + i * rowH + rowH / 2
          return (
            <g key={r.label}>
              <text x={0} y={y + 4} className="lab">{r.label}</text>
              <line x1={x(r.target)} x2={x(r.target)} y1={y - 22} y2={y + 20} className="target" />
              <text x={x(r.target)} y={y - 26} className="ax" textAnchor="middle">target {pct(r.target)}</text>
              {([['run1', r.run1, y - 7], ['run2', r.run2, y + 8]] as const).map(([k, d, yy]) => (
                <g key={k} className="hit"
                  onMouseEnter={() => setTip(`${r.label} · ${k === 'run1' ? 'run 1' : 'run 2'}: ${pct(d.v, 1)} (95% interval ${pct(d.ci[0], 1)} to ${pct(d.ci[1], 1)}) · target ${pct(r.target)}`)}
                  onMouseLeave={() => setTip(null)}>
                  <rect x={L} y={yy - 7} width={W - L - R} height={14} fill="transparent" />
                  <line x1={x(d.ci[0])} x2={x(d.ci[1])} y1={yy} y2={yy} className={k === 'run1' ? 'ci1' : 'ci2'} />
                  {k === 'run1'
                    ? <circle cx={x(d.v)} cy={yy} r={5} className="m1" />
                    : <rect x={x(d.v) - 5} y={yy - 5} width={10} height={10} className="m2" />}
                </g>
              ))}
            </g>
          )
        })}
      </svg>
    </figure>
  )
}

// ---- horizontal bars with an interval whisker (rates, errors) -----------------------------------------------
export interface BarRow { label: string; v: number; ci?: [number, number]; tone: 'ink' | 'muted' | 'faint'; note?: string }

export function HBars({ rows, max, fmt, target, targetLabel, unit }: {
  rows: BarRow[]; max: number; fmt: (v: number) => string; target?: number; targetLabel?: string; unit: string
}) {
  const [tip, setTip] = useState<string | null>(null)
  const L = 190, R = 70, rowH = 30, top = 10
  const H = top + rows.length * rowH + 24
  const x = (v: number) => L + (Math.min(max, Math.max(0, v)) / max) * (W - L - R)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * max)
  return (
    <figure className="chart">
      <Tip text={tip} />
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Bar chart, ${unit}`}>
        {ticks.map((t) => <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={top - 4} y2={H - 20} className="grid" />
          <text x={x(t)} y={H - 5} className="ax" textAnchor="middle">{fmt(t)}</text>
        </g>)}
        {target !== undefined && <>
          <line x1={x(target)} x2={x(target)} y1={top - 6} y2={H - 20} className="target" />
          <text x={x(target) + 5} y={H - 24} className="ax">{targetLabel}</text>
        </>}
        {rows.map((r, i) => {
          const y = top + i * rowH
          return (
            <g key={r.label + i} className="hit" onMouseEnter={() => setTip(`${r.label}: ${fmt(r.v)} ${unit}${r.ci ? ` (95% interval ${fmt(r.ci[0])} to ${fmt(r.ci[1])})` : ''}${r.note ? ` · ${r.note}` : ''}`)}
              onMouseLeave={() => setTip(null)}>
              <rect x={0} y={y} width={W} height={rowH - 4} fill="transparent" />
              <text x={0} y={y + 16} className="lab">{r.label}</text>
              <rect x={L} y={y + 5} width={Math.max(2, x(r.v) - L)} height={14} rx={3} className={`hbar ${r.tone}`} />
              {r.ci && <line x1={x(r.ci[0])} x2={x(r.ci[1])} y1={y + 12} y2={y + 12} className="whisk" />}
              <text x={Math.max(x(r.v), r.ci ? x(r.ci[1]) : 0) + 6} y={y + 16} className="val">{fmt(r.v)}</text>
            </g>
          )
        })}
      </svg>
    </figure>
  )
}

// ---- one line over evaluation runs (single series: the title names it) -------------------------------------
export function RunLine({ points, unit }: { points: { run: number; v: number; note: string }[]; unit: string }) {
  const [hover, setHover] = useState<number | null>(null)
  const L = 46, R = 20, top = 16, H = 210
  const maxV = Math.max(...points.map((p) => p.v)) * 1.15
  const xs = (i: number) => L + (i / Math.max(1, points.length - 1)) * (W - L - R)
  const ys = (v: number) => top + (1 - v / maxV) * (H - top - 28)
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${xs(i)},${ys(p.v)}`).join(' ')
  const ticks = [0, maxV / 3, (2 * maxV) / 3].map((t) => Math.round(t))
  const h = hover === null ? null : points[hover]
  return (
    <figure className="chart">
      <div className="ch-tip">{h ? `Run ${h.run}: ${h.v} ${unit} · ${h.note}` : 'Hover a run for what changed'}</div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Line chart: ${unit} per evaluation run`}>
        {ticks.map((t) => <g key={t}><line x1={L} x2={W - R} y1={ys(t)} y2={ys(t)} className="grid" /><text x={L - 8} y={ys(t) + 4} className="ax" textAnchor="end">{t}</text></g>)}
        <path d={d} className="line" />
        {points.map((p, i) => (
          <g key={p.run} className="hit" onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
            <rect x={xs(i) - 28} y={top} width={56} height={H - top - 20} fill="transparent" />
            {hover === i && <line x1={xs(i)} x2={xs(i)} y1={top} y2={H - 28} className="cross" />}
            <rect x={xs(i) - 5} y={ys(p.v) - 5} width={10} height={10} className="m2" />
            {(i === 0 || i === points.length - 1) && <text x={xs(i)} y={ys(p.v) - 12} className="val" textAnchor="middle">{p.v}</text>}
            <text x={xs(i)} y={H - 6} className="ax" textAnchor="middle">run {p.run}</text>
          </g>
        ))}
      </svg>
    </figure>
  )
}
