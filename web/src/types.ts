// Mirrors the JSON the engine emits (schema understudy.tick/1). Keep in sync with understudy/engine.py.
export type Provenance = 'OBSERVED' | 'DEGRADED' | 'STALE' | 'AI_INFERRED'
export type SensorStateName = 'HEALTHY' | 'DEGRADED' | 'FAILED' | 'RECOVERING'

export interface Health {
  sensor: string
  state: SensorStateName
  ros_level: number
  reason: string | null
  reliability: number
  quality: number
  agreement_z: number
  cusum: number
  since: number
  text: string
  details: Record<string, number>
}

export interface Estimate {
  schema: string
  t: number
  quantity: string
  owner: string
  value: number | null
  interval: [number | null, number | null]
  unit: string
  provenance: Provenance
  provenance_label: string
  reliability: number
  observed_from: string[]
  inferred_from: string[]
  age_s: number
  method: string
  stratum: string | null
  coverage_target: number
}

export interface Candidate {
  method: 'physics' | 'model' | 'history' | 'prior'
  rule: string
  value: number | null
  lo: number | null
  hi: number | null
  stratum: string
  n_cal: number
  sensors: string[]
}

export interface Trace {
  path: 'observed' | 'inferred' | 'stale'
  sensor?: string
  shadow?: Candidate | null
  agreement_z?: number
  chosen?: Candidate
  candidates?: Candidate[]
  alpha?: number
}

export interface StateOut {
  probs: Record<string, number>
  set: string[]
  raw: Record<string, number>
  threshold: number
  pattern: string
  provenance: Provenance
  inferred_inputs: string[]
}

export interface EngineEvent {
  t: number
  type: string
  hash: string
  sensor?: string
  [k: string]: unknown
}

export interface Tick {
  schema: 'understudy.tick/1'
  t: number
  run_id: string
  profile: string
  health: Health[]
  estimates: Estimate[]
  state: StateOut
  traces: Record<string, Trace>
  events: EngineEvent[]
  latency_ms: number
  latency_p95_ms: number
  provenance_violations: number
  audit_head: string
  mode?: 'SIMULATED' | 'LIVE' | 'REPLAY' | 'RECORDED'
  truth?: Record<string, string | number>
  source?: { online: boolean; since: number; crosscheck_paused: boolean; outside_calibration?: Record<string, string[]> }
  view?: { sensor: string; w: number; h: number; gray_b64: string } | null
  faults?: { id: number; sensor: string; kind: string; label: string; since: number }[]
  /** Demo only: what each broken sensor really measured, kept from the engine. Present while a fault is injected. */
  actual?: Record<string, number>
  step?: number
  story?: StoryState
  replay?: { step: number; of: number; original_head: string | null; matches: boolean | null }
}

export interface StoryState {
  id: string
  title: string
  index: number
  count: number
  elapsed: number
  next_at: number | null
  done: boolean
  /** Step-by-step mode: the story stops at the end of each chapter until Next. */
  hold?: boolean
  /** Waiting for Next (the session clock is stopped). */
  ready?: boolean
  chapter: { title: string; text: string; focus: string | null; view: 'console' | 'engine' } | null
}

export interface StoryInfo {
  id: string
  title: string
  device: string
  summary: string
  capabilities: number[]
  duration_s: number
  chapters: number
}

export interface SensorInfo {
  id: string
  label: string
  modality: string
  rate_hz: number
  spec: Record<string, unknown>
}

export interface ProfileDict {
  profile: string
  device: string
  tick_hz: number
  sensors: SensorInfo[]
  quantities: { id: string; owner: string; unit: string; label: string }[]
  states: string[]
  faults: Record<string, string[]>
  ui: Record<string, unknown>
}

export interface SessionInfo {
  session_id: string
  device: string
  stream: string
  kind: 'live' | 'story' | 'replay' | 'phone'
  profile: ProfileDict
  fault_kinds: string[]
  story: StoryInfo | null
}

export interface OutageReport {
  sensor: string
  t_lost: number
  t_readmitted: number
  duration_s: number
  reason: string | null
  checks: number
  inside: number
  inside_rate: number | null
  mean_abs_residual: number | null
}

export interface DeviceInfo {
  id: string
  title: string
  source: string
  trained: boolean
  readiness: boolean
  calibration?: boolean
  profile: ProfileDict
}

export interface Readiness {
  device: string
  dataset: string
  split: Record<string, string[]>
  inferability: {
    quantity: string; sensor: string; label: string; unit: string; n_test: number; mae: number; nmae: number
    r2: number; coverage_90: number; median_width: number; mae_vs_prior: number; verdict: string
  }[]
  learning_curve: { points: Record<string, { minutes: number; nmae: number }[]>; minutes_to_within_10pct: Record<string, number>; total_minutes: number }
  condition: { accuracy_all: number; majority_baseline: number; accuracy_without: Record<string, number> }
  false_alarms: FalseAlarms & { without_pause: FalseAlarms }
  detection: { window_s: number; summary: Record<string, DetSummary>; without_pause: Record<string, DetSummary> }
  notes: string[]
  history?: { run: number; date: string; false_alarms_per_hour: number; false_alarms_per_hour_no_pause: number
    detected: Record<string, string>; change: string }[]
}
export interface FalseAlarms {
  hours: number; false_alarms: number; per_hour: number; by_sensor: Record<string, number>; by_reason: Record<string, number>
  during_labelled_anomaly: number; recording_gaps: { episodes: number; sensor_events_absorbed: number }
  crosscheck_paused_share: number; latency_p95_ms: number
}
export interface DetSummary { trials: number; detected: number; median_s: number | null }

export interface LinkInfo { code: string; phone_path: string; urls: string[]; https: boolean; hosted?: boolean; usb_url: string; http_port?: number }
export interface LinkStatus {
  code: string
  connected: boolean
  sensors: Record<string, { live: boolean; packets: number; rejected: number; rate: number | null; age_s: number | null }>
  client: Record<string, string>
  frame: [number, number] | null
  subscribers: number
  last_error: string
}
export interface CalibrationReport {
  seconds_recorded: number
  axes: null | { yaw_axis: number; yaw_sign: number; pitch_axis: number; correlation: number[]; hfov_deg: number
    hfov_assumed_deg: number; residual_rms_dps: number; windows: number; gyro_spread_dps: number }
  states_used: string[]
  rows: { train: number; cal: number; test: number }
  checks: Record<string, string[]>
  inferability_test_blocks: { quantity: string; verdict: string; r2: number; coverage_90: number }[]
  notes: string[]
}
export interface CalibrationState {
  state: 'idle' | 'recording' | 'fitting' | 'done' | 'failed'
  progress?: number
  elapsed?: number
  seconds?: number
  message?: string
  report?: CalibrationReport
}

export interface AgentStatus {
  available: boolean; provider: 'ollama' | 'gemini' | null; model: string; local: boolean
  ollama: boolean; ollama_model: string; installed: string[]; gemini_key: boolean; gemini_models: string[]; mode: string
}
export interface AgentAnswer {
  question: string
  answer: string
  t: number
  model: string
  seconds: number
  retried: boolean
  timed_out?: boolean
  provider?: 'ollama' | 'gemini'
  local?: boolean
  usage?: { model_calls: number; prompt_tokens: number; output_tokens: number }
  tool_calls: { tool: string; args: Record<string, unknown> }[]
  check: { ok: boolean; numbers: { text: string; ok: boolean; issue: string | null
    source: { where: string; quantity: string | null; provenance: string | null } | null }[] }
}

interface Hyp { pass: boolean }
export interface BenchAll {
  H1: Hyp & { coverage: number; ci95_bootstrap: [number, number] }
  H2: Hyp & { median_err_shown: number; median_err_sensor: number; median_err_hold_last: number; ci95_bootstrap: [number, number] }
  H3a: Hyp & { detected: number; scenarios: number; rate: number; ci95_wilson: [number, number]; median_delay_s: number | null }
  H3b: Hyp & { detected: number; scenarios: number; rate: number; ci95_wilson: [number, number]; median_delay_s: number | null }
  H4: Hyp & { alarms: number; hours: number; per_hour: number; ci95_poisson: [number, number] }
  H5: Hyp & { provenance_violations: number; observed_from_failed_sensor: number }
}
export interface Evaluation {
  benchmark: { run1?: { all: BenchAll }; run2?: { all: BenchAll } }
  agent: {
    model: string; answers: number; first_draft_pass: number; final_pass: number; median_seconds: number
    run?: number; prompt_tokens_per_answer_median?: number; output_tokens_per_answer_median?: number
    output_tokens_per_second?: number | null; hardware?: { gpu?: string | null; model_in_gpu_memory_gb?: number }
  } | null
  agent_gemini?: { model: string; answers: number; first_draft_pass: number; final_pass: number; median_seconds: number
    prompt_tokens_per_answer_median?: number; output_tokens_per_answer_median?: number } | null
  models: Record<string, { state_accuracy: number | null; train_windows: number | null; quantities: Record<string, { nmae: number | null; physics: string[] }> }>
  skab: null | {
    history: { run: number; false_alarms_per_hour: number; change: string }[]
    inferability: { quantity: string; label: string; r2: number; nmae: number; coverage_90: number; verdict: string }[]
    false_alarms: { per_hour: number; hours: number; false_alarms: number }
    detection: Record<string, { trials: number; detected: number; median_s: number | null }>
    condition: { accuracy_all: number; majority_baseline: number } | null
  }
}
