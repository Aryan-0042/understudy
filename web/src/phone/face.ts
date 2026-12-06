// Face tracker for the webcam device: MediaPipe Face Landmarker (Apache-2.0) running in this browser.
// The WASM runtime is served by this app when it was built locally (copied from node_modules); the prebuilt console in
// the repository leaves it out to stay small, and then the same pinned version is loaded from the jsDelivr CDN. The
// model file is fetched once from Google's public model storage.
// One row per camera frame: [face present, jaw open 0..1, face x -1..1, camera blocked].
import type { FaceLandmarker } from '@mediapipe/tasks-vision'

const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'

async function wasmBase(): Promise<string> {
  const local = `${location.origin}/mediapipe/wasm`
  try {
    const r = await fetch(`${local}/vision_wasm_internal.js`, { method: 'HEAD' })
    if (r.ok && (r.headers.get('content-type') ?? '').includes('javascript')) return local
  } catch { /* not served locally */ }
  return WASM_CDN
}

export async function loadFaceTracker(): Promise<FaceLandmarker> {
  const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision')
  const fileset = await FilesetResolver.forVisionTasks(await wasmBase())
  const opts = (delegate: 'GPU' | 'CPU') => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: 'VIDEO' as const, numFaces: 1, outputFaceBlendshapes: true,
  })
  try {
    return await FaceLandmarker.createFromOptions(fileset, opts('GPU'))
  } catch {
    return await FaceLandmarker.createFromOptions(fileset, opts('CPU'))   // no WebGL: slower, same results
  }
}

/** One tracker row for this frame. `blocked`: the camera image itself is flat (covered lens), so "no face" would be
 * a statement the tracker cannot make. */
export function faceRow(tracker: FaceLandmarker, video: HTMLVideoElement, t: number, blocked: boolean): Float32Array {
  if (blocked) return new Float32Array([0, 0, 0, 1])
  const r = tracker.detectForVideo(video, t)
  const lm = r.faceLandmarks?.[0]
  if (!lm || lm.length === 0) return new Float32Array([0, 0, 0, 0])
  const jaw = r.faceBlendshapes?.[0]?.categories.find((c) => c.categoryName === 'jawOpen')?.score ?? 0
  let x = 0
  for (const p of lm) x += p.x
  return new Float32Array([1, Math.max(0, Math.min(1, jaw)), Math.max(-1, Math.min(1, (x / lm.length) * 2 - 1)), 0])
}
