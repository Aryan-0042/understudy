// Phone side of the live link: capture camera, motion sensors and microphone in the browser and stream them to the
// Understudy server as binary packets (wire format: understudy/ingest/live.py).
//
// - Camera: 160x120 grayscale, centre-cropped to 4:3, 10 frames/s.
// - Motion: DeviceMotion events arrive at an irregular ~60 Hz; they are linearly interpolated onto a 100 Hz grid so
//   the engine sees a regularly sampled stream. A gap longer than 0.3 s is left as a gap (the engine must see it).
// - Microphone: raw (echo cancellation, noise suppression and auto gain off), resampled to 16 kHz, timestamped by
//   sample count so packets join without gaps or overlaps.
// - Face tracker (webcam device only): MediaPipe Face Landmarker on each camera frame -> [present, jaw, x, blocked].
// All times are performance.now() milliseconds on the phone.
import type { FaceLandmarker } from '@mediapipe/tasks-vision'
import { faceRow, loadFaceTracker } from './face'

export const CAM_W = 160
export const CAM_H = 120
const CAM_MS = 100
const IMU_HZ = 100
const MIC_HZ = 16000
const MIC_CHUNK = 1600

export interface SenderStats {
  ws: 'idle' | 'connecting' | 'open' | 'closed'
  cam: number
  imu: number
  mic: number
  face: number
  tracker: 'off' | 'loading' | 'yes' | 'error'
  micMuted: boolean
  motion: 'unknown' | 'yes' | 'none' | 'denied'
  camera: 'unknown' | 'yes' | 'denied'
  microphone: 'unknown' | 'yes' | 'denied'
  dropped: number
  error?: string
}

export interface LinkStatusMsg {
  type: 'status'
  connected: boolean
  sensors: Record<string, { live: boolean; packets: number; rate: number | null; age_s: number | null }>
  verdict: {
    t: number
    health: { sensor: string; state: string; reason: string | null; text: string }[]
    estimates: { quantity: string; value: number | null; unit: string; provenance: string; method: string }[]
  } | null
  subscribers: number
}

function pack(header: object, body: ArrayBufferView): ArrayBuffer {
  const hb = new TextEncoder().encode(JSON.stringify(header))
  const out = new Uint8Array(4 + hb.length + body.byteLength)
  new DataView(out.buffer).setUint32(0, hb.length, true)
  out.set(hb, 4)
  out.set(new Uint8Array(body.buffer, body.byteOffset, body.byteLength), 4 + hb.length)
  return out.buffer
}

const WORKLET = `class Tap extends AudioWorkletProcessor {
  process(inputs) { const ch = inputs[0] && inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true }
}
registerProcessor('understudy-tap', Tap)`

interface MotionSample { t: number; v: number[] }

export class PhoneSender {
  stats: SenderStats = { ws: 'idle', cam: 0, imu: 0, mic: 0, face: 0, tracker: 'off', micMuted: false, motion: 'unknown',
    camera: 'unknown', microphone: 'unknown', dropped: 0 }
  private tracker: FaceLandmarker | null = null
  private ws: WebSocket | null = null
  private stream: MediaStream | null = null
  private timers: number[] = []
  private audio: AudioContext | null = null
  private motion: MotionSample[] = []
  private gridT: number | null = null
  private wake: { release: () => Promise<void> } | null = null
  private stopped = false
  private onMotion = (e: DeviceMotionEvent) => this.motionEvent(e)

  private code: string
  private onChange: (s: SenderStats) => void
  private onStatus: (s: LinkStatusMsg) => void
  private faceMode: boolean

  constructor(code: string, onChange: (s: SenderStats) => void, onStatus: (s: LinkStatusMsg) => void, face = false) {
    this.code = code
    this.onChange = onChange
    this.onStatus = onStatus
    this.faceMode = face
  }

  /** Mute the microphone for real: the browser then delivers digital silence, which the engine must notice. */
  setMicMuted(muted: boolean) {
    this.stream?.getAudioTracks().forEach((t) => { t.enabled = !muted })
    this.stats.micMuted = muted
    this.emit()
  }

  private emit() { this.onChange({ ...this.stats }) }

  private send(buf: ArrayBuffer, droppable = false) {
    const ws = this.ws
    if (!ws || ws.readyState !== WebSocket.OPEN) return false
    if (droppable && ws.bufferedAmount > 1_500_000) { this.stats.dropped++; return false }   // slow link: skip a frame
    ws.send(buf)
    return true
  }

  /** Must be called from a user gesture (iOS asks for motion permission; browsers want a tap before audio). */
  async start(video: HTMLVideoElement): Promise<void> {
    this.stopped = false
    // 1. motion permission (iOS 13+ only; other browsers have no such call)
    const DME = window.DeviceMotionEvent as unknown as { requestPermission?: () => Promise<string> } | undefined
    if (DME?.requestPermission) {
      try { this.stats.motion = (await DME.requestPermission()) === 'granted' ? 'unknown' : 'denied' } catch { this.stats.motion = 'denied' }
    }
    if (!window.DeviceMotionEvent) this.stats.motion = 'none'
    // 2. camera + microphone
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: this.faceMode ? 'user' : 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      })
      this.stats.camera = 'yes'
      this.stats.microphone = 'yes'
    } catch {
      // try each on its own so one refusal does not cost the other
      this.stream = new MediaStream()
      try { (await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } } })).getTracks().forEach((t) => this.stream!.addTrack(t)); this.stats.camera = 'yes' } catch { this.stats.camera = 'denied' }
      try { (await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })).getTracks().forEach((t) => this.stream!.addTrack(t)); this.stats.microphone = 'yes' } catch { this.stats.microphone = 'denied' }
    }
    this.emit()
    // 3. socket
    this.connect()
    // 4. capture loops
    if (this.stream.getVideoTracks().length) {
      video.srcObject = this.stream
      video.muted = true
      video.playsInline = true
      await video.play().catch(() => undefined)
      if (this.faceMode) {
        this.stats.tracker = 'loading'
        this.emit()
        try { this.tracker = await loadFaceTracker(); this.stats.tracker = 'yes' } catch (e) {
          this.stats.tracker = 'error'
          this.stats.error = `Face tracker could not load: ${e}`
        }
      }
      this.startCamera(video)
    }
    if (this.stream.getAudioTracks().length) await this.startMic(this.stream)
    if (window.DeviceMotionEvent) {
      // Listen even if a permission prompt said no: some browsers offer the prompt but deliver events anyway.
      // Whatever arrives decides; the status shown is only a guess until then.
      window.addEventListener('devicemotion', this.onMotion)
      this.timers.push(window.setInterval(() => this.flushMotion(), 100))
      // a desktop browser has the API but never fires it
      this.timers.push(window.setTimeout(() => { if (this.stats.imu === 0 && this.stats.motion === 'unknown') { this.stats.motion = 'none'; this.emit() } }, 3000))
    }
    try {
      const wl = (navigator as unknown as { wakeLock?: { request: (k: string) => Promise<{ release: () => Promise<void> }> } }).wakeLock
      this.wake = (await wl?.request('screen')) ?? null
    } catch { /* screen may sleep; streaming then pauses, which the engine reports as no data */ }
    this.timers.push(window.setInterval(() => this.emit(), 500))
  }

  private connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/v1/live/links/${this.code}/ingest`)
    ws.binaryType = 'arraybuffer'
    this.ws = ws
    this.stats.ws = 'connecting'
    this.emit()
    ws.onopen = () => {
      this.stats.ws = 'open'
      ws.send(JSON.stringify({ type: 'hello', ua: navigator.userAgent, motion: this.stats.motion, camera: this.stats.camera, mic: this.stats.microphone }))
      this.emit()
    }
    ws.onmessage = (m) => {
      if (typeof m.data !== 'string') return
      try { const s = JSON.parse(m.data); if (s.type === 'status') this.onStatus(s) } catch { /* ignore */ }
    }
    ws.onclose = (e) => {
      this.stats.ws = 'closed'
      if (e.code === 4404) this.stats.error = 'This pairing code is not known to the server (it may have restarted). Pair again on the computer.'
      if (e.code === 4409 || e.code === 4410) this.stats.error = 'Another phone (or another tab) is now streaming with this code. Reload this page to take it back.'
      this.emit()
      if (!this.stopped && e.code !== 4404 && e.code !== 4409 && e.code !== 4410) this.timers.push(window.setTimeout(() => this.connect(), 1500))
    }
  }

  private startCamera(video: HTMLVideoElement) {
    const c = document.createElement('canvas')
    c.width = CAM_W
    c.height = CAM_H
    const ctx = c.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    const gray = new Uint8Array(CAM_W * CAM_H)
    // Send only frames the camera actually delivered: re-sending the previous frame would look like a frozen
    // sensor to the engine (and would be a lie about what was observed).
    type RVFC = (cb: () => void) => number
    const rvfc = (video as unknown as { requestVideoFrameCallback?: RVFC }).requestVideoFrameCallback?.bind(video)
    // The callback only fires while the video is composited (not off-screen, not in some headless browsers), so it
    // is trusted only while it is actually firing; otherwise every tick is sent.
    let presented = 0
    let lastPresentedAt = -1e9
    let sent = -1
    if (rvfc) {
      const onFrame = () => { presented++; lastPresentedAt = performance.now(); if (!this.stopped) rvfc(onFrame) }
      rvfc(onFrame)
    }
    this.timers.push(window.setInterval(() => {
      const vw = video.videoWidth, vh = video.videoHeight
      if (!vw || !vh) return
      if (rvfc && performance.now() - lastPresentedAt < 1000) {
        if (presented === sent) return
        sent = presented
      }
      // centre crop to 4:3
      let sw = vw, sh = vh
      if (vw / vh > 4 / 3) sw = Math.round(vh * 4 / 3); else sh = Math.round(vw * 3 / 4)
      const t = performance.now()
      ctx.drawImage(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, CAM_W, CAM_H)
      const px = ctx.getImageData(0, 0, CAM_W, CAM_H).data
      let sum = 0, sq = 0
      for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
        const g = (px[j] * 77 + px[j + 1] * 150 + px[j + 2] * 29) >> 8
        gray[i] = g; sum += g; sq += g * g
      }
      if (this.send(pack({ s: 'cam', t, w: CAM_W, h: CAM_H }, gray), true)) this.stats.cam++
      if (this.tracker) {
        const mean = sum / gray.length
        const blocked = Math.sqrt(Math.max(0, sq / gray.length - mean * mean)) < 6   // same threshold as the engine
        try {
          const row = faceRow(this.tracker, video, t, blocked)
          if (this.send(pack({ s: 'face', t, rate: 10, n: 1 }, row))) this.stats.face++
        } catch { /* a frame the tracker could not process: send nothing for it */ }
      }
    }, CAM_MS))
  }

  private motionEvent(e: DeviceMotionEvent) {
    const r = e.rotationRate
    if (!r || r.alpha === null || r.alpha === undefined) return
    const a = e.accelerationIncludingGravity
    if (this.stats.motion !== 'yes') { this.stats.motion = 'yes'; this.emit() }
    this.motion.push({ t: performance.now(), v: [r.alpha ?? 0, r.beta ?? 0, r.gamma ?? 0, a?.x ?? 0, a?.y ?? 0, a?.z ?? 0] })
  }

  private flushMotion() {
    const ev = this.motion
    if (ev.length < 2) return
    const step = 1000 / IMU_HZ
    if (this.gridT === null) this.gridT = ev[0].t
    const out: number[] = []
    let t0: number | null = null
    let k = 0
    const flush = () => {
      if (t0 !== null && out.length) {
        if (this.send(pack({ s: 'imu', t: t0, rate: IMU_HZ, n: out.length / 6 }, new Float32Array(out)))) this.stats.imu++
      }
      out.length = 0
      t0 = null
    }
    while (this.gridT <= ev[ev.length - 1].t) {
      while (k < ev.length - 2 && ev[k + 1].t < this.gridT) k++
      const a = ev[k], b = ev[k + 1]
      if (b.t - a.t > 300) {            // a real gap: do not interpolate across it
        flush()
        this.gridT = b.t
        k++
        if (k >= ev.length - 1) break
        continue
      }
      const w = b.t === a.t ? 0 : Math.min(1, Math.max(0, (this.gridT - a.t) / (b.t - a.t)))
      if (t0 === null) t0 = this.gridT
      for (let i = 0; i < 6; i++) out.push(a.v[i] + (b.v[i] - a.v[i]) * w)
      this.gridT += step
      if (out.length / 6 >= 400) flush()
    }
    flush()
    // keep the last event before the grid point for the next interpolation
    while (ev.length > 2 && ev[1].t < this.gridT) ev.shift()
  }

  private async startMic(stream: MediaStream) {
    const ctx = new AudioContext()
    this.audio = ctx
    await ctx.resume().catch(() => undefined)
    const src = ctx.createMediaStreamSource(stream)
    const sr = ctx.sampleRate
    const ratio = sr / MIC_HZ
    let srcBuf = new Float32Array(0)
    let srcStart = 0           // absolute index of srcBuf[0] in the source stream
    let outIndex = 0           // absolute index of the next 16 kHz sample
    let t0: number | null = null
    const pending: number[] = []
    let pendingStart = 0
    const onChunk = (x: Float32Array) => {
      if (t0 === null) t0 = performance.now() - (x.length / sr) * 1000
      const merged = new Float32Array(srcBuf.length + x.length)
      merged.set(srcBuf)
      merged.set(x, srcBuf.length)
      srcBuf = merged
      // linear-interpolation resampling with a short box pre-filter against aliasing
      const half = Math.max(0, Math.floor(ratio / 2))
      for (;;) {
        const pos = outIndex * ratio - srcStart
        const i = Math.floor(pos)
        if (i + 1 + half >= srcBuf.length) break
        let acc = 0, n = 0
        for (let d = -half; d <= half; d++) {
          const j = i + d
          if (j < 0) continue
          const f = pos - i
          acc += srcBuf[j] * (1 - f) + srcBuf[j + 1] * f
          n++
        }
        if (pending.length === 0) pendingStart = outIndex
        pending.push(n ? acc / n : 0)
        outIndex++
        if (pending.length >= MIC_CHUNK) {
          const pcm = new Int16Array(pending.length)
          for (let q = 0; q < pending.length; q++) pcm[q] = Math.max(-32768, Math.min(32767, Math.round(pending[q] * 32768)))
          if (this.send(pack({ s: 'mic', t: t0 + (pendingStart / MIC_HZ) * 1000, rate: MIC_HZ, n: pcm.length }, pcm))) this.stats.mic++
          pending.length = 0
        }
      }
      const keep = Math.max(0, Math.floor(outIndex * ratio - srcStart) - half - 2)
      if (keep > 0) { srcBuf = srcBuf.slice(keep); srcStart += keep }
    }
    try {
      const url = URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' }))
      await ctx.audioWorklet.addModule(url)
      const node = new AudioWorkletNode(ctx, 'understudy-tap')
      node.port.onmessage = (m) => onChunk(m.data as Float32Array)
      const mute = ctx.createGain()
      mute.gain.value = 0
      src.connect(node); node.connect(mute); mute.connect(ctx.destination)
    } catch {
      // older browsers: ScriptProcessor (deprecated but widely available)
      const sp = ctx.createScriptProcessor(2048, 1, 1)
      sp.onaudioprocess = (e) => onChunk(new Float32Array(e.inputBuffer.getChannelData(0)))
      const mute = ctx.createGain()
      mute.gain.value = 0
      src.connect(sp); sp.connect(mute); mute.connect(ctx.destination)
    }
  }

  stop() {
    this.stopped = true
    window.removeEventListener('devicemotion', this.onMotion)
    this.timers.forEach((t) => { window.clearInterval(t); window.clearTimeout(t) })
    this.timers = []
    this.stream?.getTracks().forEach((t) => t.stop())
    void this.audio?.close().catch(() => undefined)
    void this.wake?.release().catch(() => undefined)
    this.tracker?.close()
    this.tracker = null
    this.ws?.close()
    this.stats.ws = 'closed'
    this.emit()
  }
}
