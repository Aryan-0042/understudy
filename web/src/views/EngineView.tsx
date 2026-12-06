import { Fragment, useState } from 'react'
import { explain, sameCand, type Explained, type Role } from '../explain'
import { METHOD_LABEL, PROV, REASON_TEXT, RULE_TEXT, num, shortHash } from '../format'
import type { Candidate, ProfileDict, Provenance, Tick } from '../types'

interface Props {
  profile: ProfileDict
  tick: Tick
  quantity: string
  onPick: (q: string) => void
}

const RPROV: Record<Provenance, string> = { OBSERVED: 'obs', DEGRADED: 'deg', STALE: 'stale', AI_INFERRED: 'ai' }
const PATH_COLOR = { obs: 'var(--accent)', ai: 'var(--hot)' }

export function EngineView({ profile, tick, quantity, onPick }: Props) {
  const [view, setView] = useState<'stages' | 'flow'>(() => {
    try { return (localStorage.getItem('us.engine.view') as 'stages' | 'flow') || 'stages' } catch { return 'stages' }
  })
  const pick = (v: 'stages' | 'flow') => {
    setView(v)
    try { localStorage.setItem('us.engine.view', v) } catch { /* private mode */ }
  }
  const x = explain(tick, profile, quantity)
  const q = profile.quantities.find((p) => p.id === quantity)
  if (!x || !q) return <main className="room"><p>Unknown quantity {quantity}.</p></main>
  const label = (s: string) => profile.sensors.find((v) => v.id === s)?.label ?? s
  const { est } = x

  return (
    <main className="room">
      <div className="eyebrow">Engine · glass box · t = {tick.t.toFixed(2)} s</div>
      <div className="qpick" role="group" aria-label="Choose a reading">
        {profile.quantities.map((p) => {
          const e = tick.estimates.find((v) => v.quantity === p.id)
          const k = e ? RPROV[e.provenance] : 'obs'
          return (
            <button key={p.id} aria-pressed={p.id === quantity} onClick={() => onPick(p.id)}>
              <span className={`mk ${k}`} />{p.id}
            </button>
          )
        })}
      </div>

      <div className="headline">
        <div>
          <div className="muted" style={{ fontSize: 14, marginBottom: 6 }}>{q.label}</div>
          <div className="big">{num(est.value)}<small>{est.unit}</small></div>
        </div>
        <div style={{ paddingBottom: 4 }}>
          <span className={`rprov ${RPROV[est.provenance]}`}>{PROV[est.provenance].label}</span>
          <div className="mono muted" style={{ fontSize: 13, marginTop: 8 }}>
            {est.provenance === 'AI_INFERRED'
              ? `90% interval ${num(est.interval[0])} – ${num(est.interval[1])}`
              : est.provenance === 'STALE' ? `held ${est.age_s.toFixed(2)} s` : 'measured'}
          </div>
        </div>
        <div className="mono faint" style={{ fontSize: 13, marginLeft: 'auto', paddingBottom: 4, textAlign: 'right' }}>
          owner sensor: {label(est.owner)}<br />audit head {shortHash(tick.audit_head)}
        </div>
      </div>

      <div className="tabs" role="tablist" aria-label="Engine view">
        <button className="tab" role="tab" aria-selected={view === 'stages'} onClick={() => pick('stages')}>Stages</button>
        <button className="tab" role="tab" aria-selected={view === 'flow'} onClick={() => pick('flow')}>Live flow</button>
      </div>

      {view === 'stages' ? <Stages x={x} label={label} /> : <Flow x={x} profile={profile} label={label} />}

      <div className="plain" aria-label="In plain words">
        {x.plain.map((p) => (
          <div key={p.k}><div className="eyebrow">{p.k}</div><p>{p.v}</p></div>
        ))}
      </div>
    </main>
  )
}

function Stages({ x, label }: { x: Explained; label: (s: string) => string }) {
  const { est, owner, trace, chosen } = x
  const details = Object.entries(owner?.details ?? {})
  const cands: Candidate[] = trace?.path === 'inferred' ? trace.candidates ?? [] : []
  return (
    <div className="stages">
      <section className="stage">
        <div className="eyebrow">1 · Sensor health</div>
        <h3>{label(est.owner)}</h3>
        <dl className="rkv">
          <dt>State</dt><dd>{owner?.state}</dd>
          <dt>Reason</dt><dd>{owner?.reason ? REASON_TEXT[owner.reason] ?? owner.reason : '—'}</dd>
          <dt>Since</dt><dd>{owner ? `${owner.since.toFixed(2)} s` : '—'}</dd>
          <dt>Quality</dt><dd>{owner?.quality.toFixed(2)}</dd>
          <dt>Disagreement z</dt><dd>{owner?.agreement_z.toFixed(2)}</dd>
          <dt>CUSUM</dt><dd>{owner?.cusum.toFixed(2)}</dd>
          {details.slice(0, 5).map(([k, v]) => (
            <Fragment key={k}><dt>{k}</dt><dd>{Number.isFinite(v) ? +v.toPrecision(4) : '—'}</dd></Fragment>
          ))}
        </dl>
        <p className="why">{owner?.text} Checks: data present, stuck, saturation, then a cross-sensor residual with CUSUM and hysteresis.</p>
      </section>

      <section className="stage">
        <div className="eyebrow">2 · Estimator chain</div>
        {trace?.path === 'observed' ? (
          <>
            <h3>Not needed: sensor trusted</h3>
            <ul className="chain">
              <li className="chosen obs"><div className="r1"><span className="m">Direct reading</span><span className="v">{num(est.value)}</span></div>
                <span className="d">{label(est.owner)}</span></li>
              {trace.shadow && (
                <li><div className="r1"><span className="m">Shadow model (cross-check)</span><span className="v">{num(trace.shadow.value)}</span></div>
                  <span className="d">from {trace.shadow.sensors.map(label).join(', ')}</span></li>
              )}
            </ul>
            <p className="why">The shadow model runs all the time. While the sensor is healthy, it is scored against it, and that keeps the calibration honest online.</p>
          </>
        ) : trace?.path === 'stale' ? (
          <><h3>Holding last value</h3><p className="why">Brief gaps under one second are held and labelled stale, not inferred.</p></>
        ) : (
          <>
            <h3>{chosen ? METHOD_LABEL[chosen.method] : '—'}</h3>
            <ul className="chain">
              {cands.map((c) => {
                const on = sameCand(c, chosen)
                return (
                  <li key={c.method + c.rule} className={on ? 'chosen' : ''}>
                    <div className="r1"><span className="m">{METHOD_LABEL[c.method]}{on ? ' · used' : ''}</span>
                      <span className="v">{num(c.value)}</span></div>
                    <span className="d">{RULE_TEXT[c.rule] ?? c.rule}</span>
                    <span className="d mono">[{num(c.lo)}, {num(c.hi)}] · n={c.n_cal}</span>
                  </li>
                )
              })}
            </ul>
            <p className="why">Fixed priority: physics, then the ML model, then last value, then prior. The first step whose inputs are all healthy wins. The others are shown for comparison.</p>
          </>
        )}
      </section>

      <section className="stage">
        <div className="eyebrow">3 · Calibration</div>
        <h3>{trace?.path === 'inferred' ? 'Conformal interval' : 'No interval needed'}</h3>
        {trace?.path === 'inferred' && chosen ? (
          <>
            <dl className="rkv">
              <dt>Target coverage</dt><dd>{(est.coverage_target * 100).toFixed(0)} %</dd>
              <dt>Stratum</dt><dd>{chosen.stratum}</dd>
              <dt>Calibration cases</dt><dd>{chosen.n_cal.toLocaleString()}</dd>
              <dt>Online α</dt><dd>{trace.alpha?.toFixed(4)}</dd>
              <dt>Width</dt><dd>{num((chosen.hi ?? 0) - (chosen.lo ?? 0))} {est.unit}</dd>
            </dl>
            <p className="why">The interval comes from held-out errors in this same situation (method, how many sensors are missing, how old the history is). α adapts online from shadow-mode misses.</p>
          </>
        ) : (
          <p className="why">A trusted measurement is shown as measured. The engine never puts a model interval on a sensor value.</p>
        )}
      </section>

      <section className="stage">
        <div className="eyebrow">4 · Output</div>
        <h3>{PROV[est.provenance].label}</h3>
        <dl className="rkv">
          <dt>Value</dt><dd>{num(est.value, est.unit)}</dd>
          <dt>Observed from</dt><dd>{est.observed_from.map(label).join(', ') || '—'}</dd>
          <dt>Inferred from</dt><dd>{est.inferred_from.map((s) => (s === 'history' ? 'history' : label(s))).join(', ') || '—'}</dd>
          <dt>Reliability</dt><dd>{est.reliability.toFixed(2)}</dd>
          <dt>Method</dt><dd>{est.method}</dd>
        </dl>
        <p className="why">The label is set by the type system: an AI estimate cannot be created with the OBSERVED tag. Every label change is written to the hash-chained log.</p>
      </section>
    </div>
  )
}

const STEPS: { k: Explained['chainStep']; t: string }[] = [
  { k: 'sensor', t: 'Direct sensor' }, { k: 'physics', t: 'Physics rule' }, { k: 'model', t: 'ML model' },
  { k: 'history', t: 'Last good value' }, { k: 'prior', t: 'Training prior' },
]
const ROLE_TEXT: Record<Role, string> = { used: 'used', check: 'cross-check', failed: 'down', idle: 'not needed' }

function Flow({ x, profile, label }: { x: Explained; profile: ProfileDict; label: (s: string) => string }) {
  const { est, roles, chainStep, trace } = x
  const ai = est.provenance === 'AI_INFERRED'
  const color = ai ? PATH_COLOR.ai : PATH_COLOR.obs
  const active = chainStep === 'stale' ? 'history' : chainStep
  // On the observed path the ML model still runs, as a shadow cross-check: show its value too.
  const cands = trace?.candidates ?? (trace?.shadow ? [trace.shadow] : [])
  const ran = new Set(cands.map((c) => c.method))
  const candVal = (k: string) => cands.find((c) => c.method === k)?.value
  const order = profile.sensors.map((s) => s.id).sort((a, b) => rank(roles[a]) - rank(roles[b]))
  const dots = (role: Role) => role === 'used' ? [0, 0.73, 1.46] : role === 'check' ? [0, 1.7] : []

  return (
    <>
      <div className={`flow ${ai ? 'ai' : 'obs'}`} style={{ ['--used' as string]: color }}>
        <div className="inputs">
          <div className="eyebrow" style={{ marginBottom: 2 }}>Inputs</div>
          {order.map((s) => (
            <div key={s} className="inrow">
              <div className={`chip ${roles[s]}`} title={label(s)}>
                <span>{s}</span><span className="role">{ROLE_TEXT[roles[s]]}</span>
              </div>
              <div className={`lane ${roles[s]}`} aria-hidden="true">
                {dots(roles[s]).map((d) => (
                  <span key={d} className="lane-dot"
                    style={{ background: roles[s] === 'used' ? color : 'var(--faint)', animationDelay: `-${d}s`,
                      animationDuration: roles[s] === 'used' ? '2.2s' : '3.4s' }} />
                ))}
                {roles[s] === 'failed' && <span className="x">×</span>}
              </div>
            </div>
          ))}
        </div>
        <div className="core">
          <div className="eyebrow">Inference</div>
          <ol>
            {STEPS.map((st) => {
              const on = st.k === active
              const v = st.k === 'sensor' ? (chainStep === 'sensor' ? est.value : null) : candVal(st.k)
              return (
                <li key={st.k} className={on ? 'core-active' : ran.has(st.k as Candidate['method']) ? 'ran' : ''}>
                  <span>{st.t}{on && chainStep === 'stale' ? ' (held)' : ''}</span>
                  <span className="mono">{v !== null && v !== undefined ? num(v) : on ? '●' : '·'}</span>
                </li>
              )
            })}
          </ol>
        </div>
        <div className="olane" aria-hidden="true">
          {[0, 0.73, 1.46].map((d) => (
            <span key={d} className="lane-dot" style={{ background: color, animationDelay: `-${d}s` }} />
          ))}
        </div>
        <div className="out">
          <div className="eyebrow">Output</div>
          <div className="v">{num(est.value)} <span className="muted" style={{ fontSize: 14 }}>{est.unit}</span></div>
          <span className={`rprov ${RPROV[est.provenance]}`}>{PROV[est.provenance].label}</span>
          <div className="mono muted" style={{ fontSize: 13, marginTop: 8 }}>
            {ai ? `90%  ${num(est.interval[0])} – ${num(est.interval[1])}` : est.provenance === 'STALE' ? 'held, < 1 s' : 'measured'}
          </div>
          <div className="to">→ UI · API · audit log</div>
        </div>
      </div>
      <p className="flowcap">{caption(x, label)}</p>
    </>
  )
}

const rank = (r: Role) => ({ used: 0, failed: 1, check: 2, idle: 3 })[r]

function caption(x: Explained, label: (s: string) => string): string {
  const { est, owner, chosen, chainStep } = x
  if (chainStep === 'sensor') return `scenario: ${label(est.owner)} healthy · reading passes straight through, shadow model cross-checks it`
  if (chainStep === 'stale') return `scenario: ${label(est.owner)} just dropped · last value held < 1 s while the engine decides`
  const why = owner?.reason ? (REASON_TEXT[owner.reason] ?? owner.reason) : 'unavailable'
  const via = chosen ? (RULE_TEXT[chosen.rule] ?? chosen.rule).toLowerCase() : 'fallback'
  return `scenario: ${label(est.owner)} ${why} · value inferred from ${via}`
}
