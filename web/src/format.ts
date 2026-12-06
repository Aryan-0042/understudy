import type { Provenance, SensorStateName } from './types'

/** Fixed decimals chosen by magnitude, so digits don't jump around between ticks. */
export function num(x: number | null | undefined, unit = ''): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—'
  const a = Math.abs(x)
  const d = a >= 1000 ? 0 : a >= 100 ? 1 : a >= 10 ? 2 : a >= 0.1 ? 3 : a === 0 ? 0 : 5
  const s = x.toFixed(d)
  return unit ? `${s} ${unit}` : s
}

export const PROV: Record<Provenance, { label: string; cls: string }> = {
  OBSERVED: { label: 'Observed', cls: 'p-obs' },
  DEGRADED: { label: 'Degraded', cls: 'p-deg' },
  STALE: { label: 'Stale', cls: 'p-stale' },
  AI_INFERRED: { label: 'AI-inferred', cls: 'p-ai' },
}

export const STATE_CLS: Record<SensorStateName, string> = {
  HEALTHY: 's-ok', DEGRADED: 's-deg', FAILED: 's-fail', RECOVERING: 's-rec',
}

export const METHOD_LABEL: Record<string, string> = {
  physics: 'Physics rule', model: 'ML model', history: 'Last good value', prior: 'Training prior',
}

export const RULE_TEXT: Record<string, string> = {
  rpm_from_vibration_1x: '1× peak in the motor vibration spectrum',
  rpm_from_vibration_1x_pump: '1× peak in the pump vibration spectrum',
  rpm_from_current_sideband: 'Slip sidebands in the motor current',
  rpm_stopped: 'Machine stopped: no rotation in vibration or current',
  'lightgbm-quantile': 'Quantile gradient boosting over the healthy sensors',
  'last-value': 'Last trusted value, widened by its age',
  'training-distribution': 'Typical range seen in training',
}

export const REASON_TEXT: Record<string, string> = {
  NO_DATA: 'no data',
  NO_PULSES: 'no pulses while the shaft turns',
  STUCK: 'stuck value',
  SATURATED: 'saturated',
  BLOCKED: 'view blocked',
  AMBIGUOUS: 'disagrees · can’t tell which',
  INCONSISTENT: 'disagrees with the other sensors',
  FAILED: 'failed',
}

export const FAULT_TEXT: Record<string, string> = {
  dropout: 'Disconnect', intermittent: 'Intermittent', stuck: 'Stuck value', noise: 'Noise',
  gain_drift: 'Gain drift', drift: 'Offset drift', saturation: 'Saturation', loose_mount: 'Loose mount',
  occlusion: 'Cover lens', spike: 'Spikes',
}

export const shortHash = (h: string | undefined) => (h ? h.slice(0, 10) : '—')
