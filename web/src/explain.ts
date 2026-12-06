// Turns one tick into "what happened" for a single quantity: which sensors fed it, which were cross-checks,
// which were down, which step of the estimator chain produced the number, and a plain-language summary.
// Everything here is derived from the tick; nothing is invented on the client.
import { METHOD_LABEL, REASON_TEXT, RULE_TEXT, num } from './format'
import type { Candidate, Estimate, Health, ProfileDict, Tick, Trace } from './types'

export type Role = 'used' | 'check' | 'failed' | 'idle'

export interface Explained {
  est: Estimate
  trace: Trace | undefined
  owner: Health | undefined
  roles: Record<string, Role>
  chosen: Candidate | null
  chainStep: 'sensor' | 'stale' | 'physics' | 'model' | 'history' | 'prior'
  plain: { k: string; v: string }[]
}

const VIRTUAL = new Set(['history', 'prior'])

export const sameCand = (a: Candidate | null | undefined, b: Candidate | null | undefined) =>
  !!a && !!b && a.method === b.method && a.rule === b.rule

export function explain(tick: Tick, profile: ProfileDict, qid: string): Explained | null {
  const est = tick.estimates.find((e) => e.quantity === qid)
  if (!est) return null
  const trace = tick.traces[qid]
  const health = Object.fromEntries(tick.health.map((h) => [h.sensor, h]))
  const owner = health[est.owner]
  const label = (s: string) => profile.sensors.find((x) => x.id === s)?.label ?? s
  const usable = (s: string) => health[s] && (health[s].state === 'HEALTHY' || health[s].state === 'DEGRADED')

  const roles: Record<string, Role> = {}
  for (const s of profile.sensors) roles[s.id] = usable(s.id) ? 'idle' : 'failed'

  let chosen: Candidate | null = null
  let chainStep: Explained['chainStep'] = 'sensor'
  if (trace?.path === 'observed') {
    roles[est.owner] = 'used'
    for (const s of trace.shadow?.sensors ?? []) if (!VIRTUAL.has(s) && roles[s] === 'idle') roles[s] = 'check'
  } else if (trace?.path === 'inferred' && trace.chosen) {
    chosen = trace.chosen
    chainStep = chosen.method
    for (const s of chosen.sensors) if (!VIRTUAL.has(s) && roles[s] !== 'failed') roles[s] = 'used'
    for (const c of trace.candidates ?? []) {
      if (sameCand(c, chosen)) continue
      for (const s of c.sensors) if (!VIRTUAL.has(s) && roles[s] === 'idle') roles[s] = 'check'
    }
  } else if (trace?.path === 'stale') {
    chainStep = 'stale'
  }

  const lo = est.interval[0]
  const hi = est.interval[1]
  const plain: { k: string; v: string }[] = []
  const ownerBad = owner && !usable(owner.sensor)
  plain.push({
    k: 'What broke',
    v: ownerBad
      ? `${label(est.owner)}: ${REASON_TEXT[owner.reason ?? ''] ?? owner.reason ?? 'failed'}. ${owner.text}`
      : owner?.state === 'DEGRADED'
        ? `${label(est.owner)} is degraded: ${owner.text}`
        : `Nothing. ${label(est.owner)} is healthy.`,
  })
  if (trace?.path === 'observed') {
    const z = trace.agreement_z ?? 0
    plain.push({ k: 'What we used', v: `${label(est.owner)}, measured directly.` })
    plain.push({
      k: 'Cross-check',
      v: trace.shadow
        ? `The other sensors predict ${num(trace.shadow.value, est.unit)}; disagreement score ${z.toFixed(2)} (alarm only if it stays high).`
        : 'No other sensor can predict this quantity, so it cannot be cross-checked.',
    })
    plain.push({ k: 'What you see', v: `${num(est.value, est.unit)}, shown as ${est.provenance_label.toLowerCase()} (solid blue).` })
  } else if (trace?.path === 'stale') {
    plain.push({ k: 'What we used', v: `The last good reading, ${est.age_s.toFixed(1)} s old.` })
    plain.push({ k: 'What you see', v: 'Held for under a second, labelled stale. After that the engine must infer or say it does not know.' })
  } else if (chosen) {
    const srcs = chosen.sensors.filter((s) => !VIRTUAL.has(s)).map(label)
    plain.push({
      k: 'What we used',
      v: `${METHOD_LABEL[chosen.method]}: ${RULE_TEXT[chosen.rule] ?? chosen.rule}` +
        (srcs.length ? ` (${srcs.join(', ')}).` : '.'),
    })
    plain.push({
      k: 'How sure',
      v: `90% interval ${num(lo)} – ${num(hi)} ${est.unit}, calibrated on ${chosen.n_cal.toLocaleString()} held-out cases like this one (${chosen.stratum}).`,
    })
    plain.push({ k: 'What you see', v: `${num(est.value, est.unit)}, marked AI-inferred (orange, hatched). It is never shown as a measurement.` })
  }
  return { est, trace, owner, roles, chosen, chainStep, plain }
}
