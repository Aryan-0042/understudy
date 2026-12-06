import { Fragment, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { GlassesView } from '../components/GlassesView'
import { FaceView } from '../components/FaceView'
import { PhoneView } from '../components/PhoneView'
import { Spark } from '../components/Spark'
import { FAULT_TEXT, METHOD_LABEL, PROV, REASON_TEXT, STATE_CLS, num, shortHash } from '../format'
import type { EngineEvent, Health, OutageReport, ProfileDict, Tick } from '../types'

interface Props {
  sid: string
  profile: ProfileDict
  tick: Tick
  history: Tick[]
  events: EngineEvent[]
  readonly?: boolean
  onOpen: (quantity: string) => void
}

/** Demo-only comparison: the hidden true reading against what the engine shows. */
function Actual({ v, e, iv }: { v: number; e: number | null; iv: [number | null, number | null] | null }) {
  const off = e === null ? null : Math.abs(e - v)
  const lo = iv?.[0], hi = iv?.[1]
  const inside = lo != null && hi != null ? v >= lo && v <= hi : null
  return (
    <div className="actual" title="What the sensor really measured. Hidden from the engine; shown only because the demo injected this fault.">
      Actual {num(v)}{off !== null && <> · off by {offText(off, v)}</>}
      {inside !== null && <> · <b className={inside ? 'in' : 'out'}>{inside ? 'in' : 'outside'} 90%</b></>}
    </div>
  )
}

/** The error, with no more decimals than the value itself is shown with. */
function offText(off: number, v: number): string {
  const d = (num(v).split('.')[1] ?? '').length
  const step = 10 ** -d
  return off < step / 2 ? `<${step.toFixed(d)}` : off.toFixed(d)
}

const STATE_TEXT: Record<string, string> = {
  OFF: 'Off', NORMAL: 'Normal', IMBALANCE: 'Imbalance', MISALIGNMENT: 'Misalignment',
  BEARING_OUTER_RACE: 'Bearing outer-race defect', OVERLOAD: 'Overload', ANOMALY: 'Anomaly',
  CONVERSATION: 'In conversation', QUIET: 'Quiet, looking around', WALKING: 'Walking',
  STILL: 'Held still', HANDHELD: 'Hand-held, moving', TALKING: 'Talking', LISTENING: 'In view, quiet', AWAY: 'Nobody in view',
}

export function Console({ sid, profile, tick, history, events, readonly = false, onOpen }: Props) {
  const label = (s: string) => profile.sensors.find((x) => x.id === s)?.label ?? s
  return (
    <>
    {tick.source && !tick.source.online && (
      <div className="banner" role="status">Data source offline since t = {tick.source.since.toFixed(0)} s: every sensor went
        silent at once (logger or link stopped). Values below are held or inferred.</div>
    )}
    {tick.source?.crosscheck_paused && (
      <div className="banner soft" role="status">The machine looks abnormal, so sensors are expected to disagree with each
        other. Cross-checks are paused; no-data and stuck checks still run.</div>
    )}
    {Object.keys(tick.source?.outside_calibration ?? {}).length > 0 && (
      <OutsideCalibration ood={tick.source!.outside_calibration!} label={(q) => profile.quantities.find((x) => x.id === q)?.label ?? q} />
    )}
    <main className="console">
      <section className="col" aria-label="Sensors">
        <h2><span className="eyebrow">Sensors · {profile.sensors.length}</span>
          <ClearAll sid={sid} disabled={readonly || !tick.faults?.length} /></h2>
        {tick.health.map((h) => (
          <SensorRow key={h.sensor} sid={sid} h={h} label={label(h.sensor)}
            modality={profile.sensors.find((s) => s.id === h.sensor)?.modality ?? ''}
            kinds={profile.faults[h.sensor] ?? []} readonly={readonly}
            fault={tick.faults?.find((f) => f.sensor === h.sensor)?.label} />
        ))}
        <p className="faint" style={{ fontSize: 13, marginTop: 12 }}>
          {readonly
            ? 'Replay: faults come from the recorded tape, so the Break buttons are off.'
            : '“Break” injects a real fault into the raw signal (the engine is not told). The engine has to notice on its own.'}
        </p>
      </section>

      <section className="col" aria-label="Quantities">
        <h2><span className="eyebrow">Readings · last 60 s</span>
          <span className="faint" style={{ fontSize: 13 }}>Click a reading to see how it was produced</span></h2>
        {profile.ui.template === 'glasses' && <GlassesView sid={sid} tick={tick} readonly={readonly} />}
        {profile.ui.template === 'phone' && <PhoneView tick={tick} />}
        {profile.ui.template === 'face' && <FaceView tick={tick} />}
        <div className="qgrid">
          {profile.quantities.map((q) => {
            const e = tick.estimates.find((x) => x.quantity === q.id)
            if (!e) return null
            const ai = e.provenance === 'AI_INFERRED'
            const tr = tick.traces[q.id]
            const src = ai && tr?.chosen
              ? `${METHOD_LABEL[tr.chosen.method]} · from ${listShort(tr.chosen.sensors.filter((s) => s !== 'history' && s !== 'prior').map(label)) || tr.chosen.rule}`
              : e.provenance === 'STALE' ? `Last good value, ${e.age_s.toFixed(1)} s old`
                : `${label(e.owner)}`
            return (
              <button key={q.id} className={`qcard ${ai ? 'ai' : ''} ${e.provenance === 'STALE' ? 'stale' : ''}`}
                onClick={() => onOpen(q.id)} aria-label={`${q.label}: ${num(e.value, e.unit)}, ${PROV[e.provenance].label}`}>
                <div className="top">
                  <div><div className="label">{q.label}</div><div className="qid">{q.id}</div></div>
                  <span className={`prov ${PROV[e.provenance].cls}`}>{PROV[e.provenance].label}</span>
                </div>
                <div className="val">{num(e.value)}<small>{e.unit}</small></div>
                <div className="iv">{ai ? `90%  ${num(e.interval[0])} – ${num(e.interval[1])}` : ''}</div>
                <Spark history={history} quantity={q.id} />
                <div className="src">{src}</div>
                {tick.actual?.[q.id] !== undefined && <Actual v={tick.actual[q.id]} e={e.value} iv={ai ? e.interval : null} />}
              </button>
            )
          })}
        </div>
        {Object.keys(tick.actual ?? {}).length > 0 && (
          <p className="faint actual-note">
            <span className="swatch" aria-hidden="true" /> Thin line and <b>Actual</b>: what the broken sensor really
            measured. The engine never sees this; the demo can show it only because it injected the fault itself.
          </p>
        )}
      </section>

      <aside className="col" aria-label="Machine state and log">
        <StatePanel tick={tick} label={label} />
        {tick.truth && <Truth truth={tick.truth} mode={tick.mode} />}
        <Reports sid={sid} label={label} events={events} />
        <div className="section">
          <h2><span className="eyebrow">Event log · hash-chained</span><Verify sid={sid} /></h2>
          <EventLog events={events} label={label} />
        </div>
        <div className="section">
          <dl className="kv">
            <dt>Engine latency p95</dt><dd>{tick.latency_p95_ms.toFixed(1)} ms</dd>
            <dt>Provenance violations</dt><dd>{tick.provenance_violations}</dd>
            <dt>Audit head</dt><dd>{shortHash(tick.audit_head)}</dd>
          </dl>
        </div>
      </aside>
    </main>
    </>
  )
}

/** Learned cross-checks the engine skipped this tick because their inputs are outside what calibration covered. */
function OutsideCalibration({ ood, label }: { ood: Record<string, string[]>; label: (q: string) => string }) {
  const feats = [...new Set(Object.values(ood).flat())]
  return (
    <div className="banner soft" role="status">
      Outside what calibration covered ({listShort(feats)}): {Object.keys(ood).length} learned
      cross-check{Object.keys(ood).length === 1 ? '' : 's'} paused ({listShort(Object.keys(ood).map(label))}).
      A model cannot vouch for conditions it never saw. Physics checks and no-data / stuck / blocked checks still run;
      recalibrate including this activity to cover it.
    </div>
  )
}

/** "A, B and 5 more": the engine view lists every input; a card only needs the gist. */
function listShort(xs: string[], n = 2): string {
  return xs.length <= n + 1 ? xs.join(', ') : `${xs.slice(0, n).join(', ')} and ${xs.length - n} more`
}

const TRUTH_LABEL: Record<string, string> = {
  state: 'True state', rpm: 'True speed (rpm)', bearing_temp: 'True bearing temp (°C)', load: 'Load',
  session: 'Recording', dataset: 'Dataset', speaking: 'Partner speaking', partner_in_view: 'Partner in view',
  head_yaw: 'Head heading (°)', turn_rate: 'Turn rate (°/s)',
}

function Truth({ truth, mode }: { truth: Record<string, string | number>; mode?: string }) {
  const recorded = mode === 'RECORDED' || truth.dataset !== undefined
  return (
    <div className="section">
      <h2><span className="eyebrow">{recorded ? 'Dataset label · recorded' : 'Ground truth · twin only'}</span></h2>
      <dl className="kv">
        {Object.entries(truth).map(([k, v]) => (
          <Fragment key={k}>
            <dt>{recorded && k === 'state' ? 'Labelled state' : TRUTH_LABEL[k] ?? k}</dt>
            <dd>{k === 'state' ? (STATE_TEXT[String(v)] ?? String(v)) : k === 'load' ? `${(Number(v) * 100).toFixed(0)} %` : String(v)}</dd>
          </Fragment>
        ))}
      </dl>
      <p className="faint" style={{ fontSize: 13, margin: '8px 0 0' }}>
        {recorded
          ? 'The dataset’s own anomaly label for this moment. The engine never sees it; it is shown only to check the engine.'
          : 'The engine never sees this panel’s numbers. They exist only because the machine is simulated.'}
      </p>
    </div>
  )
}

function SensorRow({ sid, h, label, modality, kinds, fault, readonly }:
  { sid: string; h: Health; label: string; modality: string; kinds: string[]; fault?: string; readonly: boolean }) {
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const f = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false)
    document.addEventListener('mousedown', f)
    return () => document.removeEventListener('mousedown', f)
  }, [open])
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    setOpen(false)
    try { await fn() } finally { setBusy(false) }
  }
  return (
    <div className="sensor">
      <div>
        <div className="name">{label}</div>
        <div className="faint mono" style={{ fontSize: 12 }}>{h.sensor} · {modality}</div>
      </div>
      <span className={`pill ${STATE_CLS[h.state]}`}>{h.state}</span>
      <div className="sub">
        <span className="rel" title={`reliability ${h.reliability.toFixed(2)}`}><i style={{ width: `${h.reliability * 100}%` }} /></span>
        <span>{h.state === 'HEALTHY' ? 'checks normal' : (REASON_TEXT[h.reason ?? ''] ?? h.reason ?? h.text)}
          {h.state === 'RECOVERING' && ' · on probation'}</span>
      </div>
      <div className="acts">
        <div className="menu" ref={ref}>
          <button className="btn danger" disabled={busy || readonly} aria-haspopup="menu" aria-expanded={open}
            onClick={() => setOpen((o) => !o)}>Break ▾</button>
          {open && (
            <div className="menu-pop" role="menu">
              {kinds.map((k) => (
                <button key={k} role="menuitem" onClick={() => act(() => api.inject(sid, h.sensor, k))}>
                  {FAULT_TEXT[k] ?? k}
                </button>
              ))}
            </div>
          )}
        </div>
        {fault && (
          <button className="btn" disabled={busy || readonly} onClick={() => act(() => api.clear(sid, h.sensor))}>Repair</button>
        )}
        {fault && <span className="faint" style={{ fontSize: 13, alignSelf: 'center' }}>injected: {fault}</span>}
      </div>
    </div>
  )
}

function ClearAll({ sid, disabled }: { sid: string; disabled: boolean }) {
  return <button className="btn" disabled={disabled} onClick={() => api.clear(sid)}>Repair all</button>
}

function StatePanel({ tick, label }: { tick: Tick; label: (s: string) => string }) {
  const st = tick.state
  const rows = Object.entries(st.probs).sort((a, b) => b[1] - a[1])
  const ai = st.provenance === 'AI_INFERRED'
  return (
    <div className="section">
      <h2><span className="eyebrow">Machine condition</span>
        <span className={`prov ${PROV[st.provenance].cls}`}>{PROV[st.provenance].label}</span></h2>
      <div className="bars">
        {rows.map(([k, p]) => (
          <div key={k} className={`row ${st.set.includes(k) ? 'in-set' : ''}`}>
            <span className="lab">{STATE_TEXT[k] ?? k}</span>
            <span className="track"><i style={{ width: `${Math.max(1, p * 100)}%` }} /></span>
            <span className="mono tnum" style={{ textAlign: 'right' }}>{(p * 100).toFixed(p > 0.995 ? 1 : 0)}%</span>
          </div>
        ))}
      </div>
      <div className="setline">90% set: <b>{st.set.map((s) => STATE_TEXT[s] ?? s).join(' or ')}</b>
        {st.set.length > 1 && <span className="muted"> (the engine is not sure which)</span>}</div>
      {ai && (
        <div className="callout">
          Some inputs are missing ({st.inferred_inputs.map(label).join(', ')}), so this condition is partly inferred.
          The set widens rather than guessing.
        </div>
      )}
    </div>
  )
}

function Reports({ sid, label, events }: { sid: string; label: (s: string) => string; events: EngineEvent[] }) {
  const reps = events.filter((e) => e.type === 'readmitted').map((e) => e.report as OutageReport).reverse()
  if (!reps.length) return null
  return (
    <div className="section">
      <h2><span className="eyebrow">Outage reports</span><span className="faint mono" style={{ fontSize: 12 }}>{sid}</span></h2>
      {reps.slice(0, 3).map((r) => (
        <div key={`${r.sensor}-${r.t_lost}`} className="callout obs" style={{ marginTop: 8 }}>
          <b>{label(r.sensor)}</b> was out {r.duration_s.toFixed(1)} s ({REASON_TEXT[r.reason ?? ''] ?? r.reason}).
          When it came back, its readings fell inside the engine’s inferred interval in{' '}
          <b className="mono">{r.inside}/{r.checks}</b> checks{r.inside_rate !== null ? ` (${(r.inside_rate * 100).toFixed(0)}%)` : ''}.
        </div>
      ))}
    </div>
  )
}

function Verify({ sid }: { sid: string }) {
  const [res, setRes] = useState<string | null>(null)
  return (
    <span style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
      {res && <span className="mono" style={{ fontSize: 12 }}>{res}</span>}
      <button className="btn" onClick={async () => {
        try {
          const v = await api.verify(sid)
          setRes(v.ok ? `✓ ${v.entries} entries intact` : `✗ broken at #${v.first_bad_index}`)
        } catch (e) { setRes(String(e)) }
      }}>Verify</button>
    </span>
  )
}

function eventText(e: EngineEvent, label: (s: string) => string): string {
  const s = e.sensor ? label(e.sensor) : ''
  switch (e.type) {
    case 'fault_injected': return `Fault injected on ${s}: ${e.label}`
    case 'fault_cleared': return `Fault removed from ${s}`
    case 'state_change': return `${s}: ${e.frm} → ${e.to}${e.reason ? ` (${REASON_TEXT[e.reason as string] ?? e.reason})` : ''}`
    case 'readmitted': return `${s} re-admitted after probation`
    case 'readmission_rejected': return `${s} failed probation, still excluded`
    case 'source_offline': return 'Data source offline: every sensor silent at once'
    case 'source_online': return 'Data source back online'
    case 'crosscheck_paused': return 'Machine abnormal: cross-checks paused'
    case 'crosscheck_resumed': return 'Machine normal again: cross-checks resumed'
    case 'pair_resolved': return `${s} is the faulty one: the remaining sensors side with ${label(String(e.other))}`
    case 'history_rolled_back': return `${String(e.quantity)}: last good value moved back to t = ${e.to_t} s (later readings were already wrong)`
    case 'feature_error': return `${s}: its data could not be read this tick (${String(e.error)}); treated as a gap`
    default: return e.type
  }
}

function EventLog({ events, label }: { events: EngineEvent[]; label: (s: string) => string }) {
  if (!events.length) return <p className="faint" style={{ fontSize: 13 }}>No events yet. Break a sensor to start.</p>
  return (
    <ol className="log">
      {events.slice().reverse().slice(0, 60).map((e) => (
        <li key={e.hash}>
          <span className="t">{e.t.toFixed(2)}</span>
          <span>{eventText(e, label)}<div className="h">#{shortHash(e.hash)}</div></span>
        </li>
      ))}
    </ol>
  )
}
