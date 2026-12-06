// SNH-AI-04 "SenseFusion", official wording (from the AI-track page), mapped to what Understudy does
// and where the evidence is. "story" is the guided run that shows it live; tests are in the repo.

export interface Requirement {
  id: string
  official: string
  how: string
  evidence: string
  story?: string
  open?: 'console' | 'engine'
}

export const CAPABILITIES: Requirement[] = [
  {
    id: '1', official: 'Detect missing or degraded modalities',
    how: 'Per-sensor checks (no data, stuck, saturated, blocked view), then a cross-sensor residual with CUSUM and hysteresis catches faults that send no error, such as a loose mount or a slow drift.',
    evidence: 'Story checks: tacho FAILED (no data), loose mount FAILED (inconsistent), camera FAILED (blocked), glasses mics covered FAILED (inconsistent with lip motion). On real SKAB recordings: 1.74 false alarms per hour (Readiness page).',
    story: 'silent-loose-mount',
  },
  {
    id: '2', official: 'Estimate reliability of the remaining modalities',
    how: 'Every sensor carries a state (healthy, degraded, failed, recovering) and a reliability score. Leave-one-out isolation says which sensor is wrong, or reports an ambiguous pair when it cannot tell.',
    evidence: 'Story "Glasses: the gyro starts to drift": gyro and camera are first reported AMBIGUOUS; a sequential evidence test on the third witness (voice direction at the mics) then blames the gyro, never the camera.',
    story: 'glasses-gyro-drift',
  },
  {
    id: '3', official: 'Generate a temporary representation of missing information',
    how: 'A chain per quantity: physics rule, then a quantile ML model over the healthy sensors, then last good value, then training prior. The first step whose inputs are all healthy is used.',
    evidence: 'Story checks the method: speed from the 1× vibration peak; with two sensors down, from the pump accelerometer instead.',
    story: 'speed-without-tacho', open: 'engine',
  },
  {
    id: '4', official: 'Quantify uncertainty',
    how: 'Every inferred value has a 90% interval from split-conformal calibration, stratified by method, missing-sensor count and data age, and adapted online from shadow-mode misses.',
    evidence: 'Engine view → Calibration shows the stratum, number of calibration cases and the online α for every inferred value.',
    story: 'two-sensors-down', open: 'engine',
  },
  {
    id: '5', official: 'Continue operation without falsely presenting inference as observation',
    how: 'Provenance is enforced in the type system: an estimate can only be marked Observed with a token minted from a healthy sensor reading. The UI draws AI-inferred values orange and hatched; every label change is hash-chained.',
    evidence: 'tests/test_provenance.py: forging an Observed value raises; audit chain tamper is detected. The console shows the live provenance-violation count (0).',
    story: 'camera-covered',
  },
  {
    id: '6', official: 'Recalibrate when the missing sensor becomes available again',
    how: 'A returning sensor is on probation: its readings are compared with the engine’s inferred range for 2 s before it is trusted again. Each outage ends with a report of how often it landed inside.',
    evidence: 'Story checks re-admission for the tachometer, accelerometer, camera and RTD; the outage report appears in the console.',
    story: 'speed-without-tacho',
  },
]

export const EXPECTED: Requirement[] = [
  {
    id: 'a', official: 'At least three modalities',
    how: 'Pump twin: shaft pulses, vibration, audio, motor current, contact temperature, thermal image. Glasses twin: camera, IMU, 5-mic array. Real SKAB data: 8 sensors. Your own phone, live: camera, gyro + accelerometer, microphone.',
    evidence: 'Profiles in profiles/. Sensor models use datasheet figures, e.g. PCB 603C01 accelerometer and ICS-43434 microphone. The phone is calibrated from its own 60–180 s recording (gyro axis and lens field of view measured, not assumed); cover its camera and view motion comes from the gyro.', open: 'console',
  },
  {
    id: 'b', official: 'Intentional sensor failure',
    how: '“Break” injects ten fault types into the raw signal (disconnect, intermittent, stuck, noise, gain or offset drift, saturation, loose mount, occlusion, spikes). The engine is not told.',
    evidence: 'Faults follow the Ni et al. sensor-fault taxonomy; every injection is in the audit log.', open: 'console',
  },
  {
    id: 'c', official: 'Adaptive reconstruction',
    how: 'The chain adapts to what is still healthy: different physics rules, different ML inputs, history only when nothing else is left.',
    evidence: 'Story "Two sensors down": speed switches from motor to pump vibration physics when the motor accelerometer is gone.',
    story: 'two-sensors-down', open: 'engine',
  },
  {
    id: 'd', official: 'Uncertainty visualization',
    how: 'Interval bands on every inferred trend, the 90% interval on each card, the calibration stage in the engine view, and a condition set that widens instead of guessing.',
    evidence: 'Console cards and Engine view → Stages / Live flow.', story: 'speed-without-tacho', open: 'engine',
  },
]
