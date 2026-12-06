import { useEffect, useState } from 'react'
import { api } from '../api'
import type { DetSummary, Readiness as R } from '../types'

const VERDICT: Record<string, { cls: string; text: string }> = {
  good: { cls: 'v-good', text: 'Can stand in' },
  partial: { cls: 'v-part', text: 'Partly' },
  'not inferable': { cls: 'v-no', text: 'Cannot infer' },
}

export function Readiness({ device, onOpen }: { device: string; onOpen: () => void }) {
  const [r, setR] = useState<R | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.readiness(device).then(setR).catch((e) => setErr(String(e))) }, [device])
  if (err) return <main className="gallery"><p className="err">{err}</p></main>
  if (!r) return <main className="gallery"><p className="empty">Loading the readiness report…</p></main>

  const fa = r.false_alarms
  const nTest = r.split.test?.length ?? 0
  return (
    <main className="gallery readiness">
      <div className="eyebrow">Readiness · {r.dataset}</div>
      <h1>Which sensors can this machine do without?</h1>
      <p className="lede">
        Measured on {nTest} recordings the models never saw ({fa.hours} hours). Training used{' '}
        {Math.round(r.learning_curve.total_minutes)} minutes from other recordings. Nothing here is simulated.
      </p>
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 26 }}>
        <button className="btn solid" onClick={onOpen}>Replay held-out data in the console</button>
      </div>

      <h2 className="eyebrow sec">1 · If this sensor fails, can the others stand in?</h2>
      <table className="req-table num">
        <thead>
          <tr><th>Sensor → quantity</th><th>Verdict</th><th>R²</th><th>Error vs spread</th><th>90% range holds</th>
            <th>Error vs “unknown”</th></tr>
        </thead>
        <tbody>
          {r.inferability.map((q) => (
            <tr key={q.quantity}>
              <th scope="row"><div className="req">{q.label}</div><span className="mono faint">{q.sensor} · {q.unit}</span></th>
              <td><span className={`verdict ${VERDICT[q.verdict]?.cls ?? ''}`}>{VERDICT[q.verdict]?.text ?? q.verdict}</span></td>
              <td className="mono">{q.r2.toFixed(2)}</td>
              <td className="mono">{q.nmae.toFixed(2)}</td>
              <td className="mono">{(q.coverage_90 * 100).toFixed(0)}%{q.coverage_90 < 0.85 && <span className="warn" title="Below the 90% target on unseen recordings"> ▲ below target</span>}</td>
              <td className="mono">{(q.mae_vs_prior * 100).toFixed(0)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        R² and error are for the stand-in model with every other sensor present. “Error vs spread” is mean error divided by
        the quantity’s standard deviation. “90% range holds” is how often the true value fell inside the engine’s 90%
        range; below 90% means these recordings drift more than the calibration set did. “Error vs unknown” compares
        with just showing the training average.
      </p>

      <h2 className="eyebrow sec">2 · How much past data is needed?</h2>
      <p className="note" style={{ marginTop: 0 }}>
        Error of the stand-in model on the held-out recordings, trained on the first N minutes of history. The dashed line
        is the error with all {Math.round(r.learning_curve.total_minutes)} minutes. Hover a point for its value.
      </p>
      <div className="curves">
        {r.inferability.map((q) => (
          <Curve key={q.quantity} title={q.label} pts={r.learning_curve.points[q.quantity] ?? []}
            enough={r.learning_curve.minutes_to_within_10pct[q.quantity]} total={r.learning_curve.total_minutes} />
        ))}
      </div>

      <h2 className="eyebrow sec">3 · Does it cry wolf? Does it catch real faults?</h2>
      <div className="kgrid">
        <Kpi big={fa.per_hour.toFixed(2)} unit="false alarms / hour"
          sub={`With the anomaly-aware pause. Without it: ${fa.without_pause.per_hour.toFixed(2)} / hour.`} />
        <Kpi big={String(fa.recording_gaps.episodes)} unit="recording gaps"
          sub="Moments when every sensor went silent together. Reported once as “source offline”, not as sensor faults." />
        <Kpi big={`${(fa.crosscheck_paused_share * 100).toFixed(0)}%`} unit="of time cross-checks paused"
          sub="The machine itself was abnormal, so sensor-to-sensor disagreement was expected." />
        <Kpi big={`${fa.latency_p95_ms.toFixed(1)} ms`} unit="engine time per tick (p95)" sub="Full engine on this laptop’s CPU." />
      </div>
      <table className="req-table num" style={{ marginTop: 14 }}>
        <thead><tr><th>Injected fault</th><th>Caught (pause on)</th><th>Median time</th><th>Caught (pause off)</th><th>Median time</th></tr></thead>
        <tbody>
          {Object.entries(r.detection.summary).map(([k, d]) => (
            <tr key={k}>
              <th scope="row" className="req">{k}</th>
              <td className="mono">{frac(d)}</td><td className="mono">{med(d)}</td>
              <td className="mono">{frac(r.detection.without_pause[k])}</td><td className="mono">{med(r.detection.without_pause[k])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Faults were injected into each sensor at random moments of held-out recordings; “caught” means the sensor left
        HEALTHY within {r.detection.window_s} s. The pause trades some silent-fault sensitivity during machine anomalies for
        far fewer false alarms; both sides are shown.
      </p>

      <h2 className="eyebrow sec">4 · Machine condition (normal vs anomaly)</h2>
      <div className="kgrid">
        <Kpi big={`${(r.condition.accuracy_all * 100).toFixed(1)}%`} unit="accuracy, all sensors"
          sub={`Always answering “normal” would score ${(r.condition.majority_baseline * 100).toFixed(1)}%.`} />
      </div>
      <table className="req-table num" style={{ marginTop: 14 }}>
        <thead><tr><th>Without this sensor</th>{Object.keys(r.condition.accuracy_without).map((s) => <th key={s}>{s}</th>)}</tr></thead>
        <tbody><tr><th scope="row" className="req">accuracy</th>
          {Object.values(r.condition.accuracy_without).map((v, i) => <td key={i} className="mono">{(v * 100).toFixed(1)}%</td>)}</tr></tbody>
      </table>

      {r.history && r.history.length > 1 && (
        <>
          <h2 className="eyebrow sec">5 · How these numbers changed</h2>
          <table className="req-table num">
            <thead><tr><th>Run</th><th>False alarms / h</th><th>Dropout</th><th>Stuck</th><th>Drift</th><th>Noise</th><th>What changed</th></tr></thead>
            <tbody>
              {r.history.map((h) => (
                <tr key={h.run}>
                  <th scope="row" className="mono">{h.run}<div className="faint" style={{ fontSize: 12 }}>{h.date}</div></th>
                  <td className="mono">{h.false_alarms_per_hour.toFixed(2)}<div className="faint">no pause {h.false_alarms_per_hour_no_pause.toFixed(2)}</div></td>
                  {['dropout', 'stuck', 'drift', 'noise'].map((k) => <td key={k} className="mono">{h.detected[k] ?? '—'}</td>)}
                  <td style={{ fontSize: 13 }}>{h.change}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">Every run is on the same held-out recordings. Changes were chosen using calibration data or
            fixes to the test itself, never by tuning on these recordings.</p>
        </>
      )}

      <ul className="note" style={{ marginTop: 26 }}>{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>
    </main>
  )
}

const frac = (d?: DetSummary) => (d ? `${d.detected} / ${d.trials}` : '—')
const med = (d?: DetSummary) => (d && d.median_s !== null ? `${d.median_s.toFixed(1)} s` : '—')

function Kpi({ big, unit, sub }: { big: string; unit: string; sub: string }) {
  return (
    <div className="kpi">
      <div className="big mono">{big}</div>
      <div className="unit">{unit}</div>
      <div className="sub">{sub}</div>
    </div>
  )
}

/** One learning curve: nMAE vs minutes of training history (log x). Single series, so no legend. */
function Curve({ title, pts, enough, total }: { title: string; pts: { minutes: number; nmae: number }[]; enough: number; total: number }) {
  const [hover, setHover] = useState<number | null>(null)
  const W = 260, H = 120, L = 34, Rr = 8, T = 10, B = 22
  if (pts.length < 2) return null
  const xs = pts.map((p) => Math.log10(p.minutes))
  const x0 = Math.min(...xs), x1 = Math.max(...xs)
  const ymax = Math.max(...pts.map((p) => p.nmae)) * 1.1 || 1
  const x = (m: number) => L + ((Math.log10(m) - x0) / (x1 - x0 || 1)) * (W - L - Rr)
  const y = (v: number) => T + (1 - v / ymax) * (H - T - B)
  const final = pts[pts.length - 1].nmae
  const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.minutes).toFixed(1)},${y(p.nmae).toFixed(1)}`).join('')
  const ticks = [5, 20, 80, 320].filter((m) => m >= pts[0].minutes && m <= total)
  const h = hover !== null ? pts[hover] : null
  return (
    <figure className="curve">
      <figcaption>
        <span>{title}</span>
        <span className="faint mono">{enough >= total - 0.5 ? 'still improving' : `≈ ${Math.round(enough)} min is enough`}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: error from ${pts[0].nmae} to ${final}`}>
        {[0, ymax / 2].map((v) => (
          <g key={v}><line x1={L} x2={W - Rr} y1={y(v)} y2={y(v)} stroke="var(--rule)" />
            <text x={L - 5} y={y(v) + 4} textAnchor="end" className="ax">{v.toFixed(2)}</text></g>
        ))}
        {ticks.map((m) => <text key={m} x={x(m)} y={H - 6} textAnchor="middle" className="ax">{m}′</text>)}
        <line x1={L} x2={W - Rr} y1={y(final)} y2={y(final)} stroke="var(--ink-3)" strokeDasharray="3 3" />
        <path d={d} fill="none" stroke="var(--ink)" strokeWidth={2} />
        {pts.map((p, i) => (
          <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
            <circle cx={x(p.minutes)} cy={y(p.nmae)} r={10} fill="transparent" />
            <circle cx={x(p.minutes)} cy={y(p.nmae)} r={hover === i ? 5 : 4} fill="var(--card)" stroke="var(--ink)" strokeWidth={2} />
          </g>
        ))}
        {h && (
          <g transform={`translate(${Math.min(x(h.minutes), W - 96)},${Math.max(4, y(h.nmae) - 34)})`} pointerEvents="none">
            <rect width={92} height={26} rx={2} fill="var(--ink)" />
            <text x={6} y={17} className="tip">{Math.round(h.minutes)} min · {h.nmae.toFixed(3)}</text>
          </g>
        )}
      </svg>
    </figure>
  )
}
