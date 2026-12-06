// Browser preview (GitHub Pages): the console replays runs recorded from the real engine (scripts/record_preview.py).
// Nothing is computed here. Anything that needs the engine (Break, Repair, Ask, tapes, phones) says so instead.
import type { AgentStatus, SessionInfo, Tick } from './types'

export const PREVIEW = import.meta.env.VITE_PREVIEW === '1'

/** A device opened without a story plays this recording. */
const STORY_FOR: Record<string, string> = { 'pump-motor-twin': 'speed-without-tacho', 'ar-glasses-twin': 'glasses-mics-covered' }

const AGENT_OFF: AgentStatus = {
  available: false, provider: null, model: '', local: false, ollama: false, ollama_model: '', installed: [],
  gemini_key: false, gemini_models: [], mode: 'preview',
}

/** Where to read how to run the real thing: the repository this preview was published from. */
export function repoUrl(): string {
  const host = location.hostname
  const repo = location.pathname.split('/').filter(Boolean)[0]
  return host.endsWith('.github.io') && repo ? `https://github.com/${host.split('.')[0]}/${repo}#readme` : '#'
}

export class PreviewOnly extends Error {}

/** Tell the page (a toast) and the caller (an error) that this needs the engine. */
export function previewBlocked(what: string): never {
  window.dispatchEvent(new CustomEvent('preview-blocked', { detail: what }))
  throw new PreviewOnly(`${what} needs the engine running; this is a recorded preview`)
}

async function data<T>(path: string): Promise<T> {
  const r = await fetch(`preview/${path}`)
  if (!r.ok) throw new Error(`Not part of the preview (${r.status})`)
  return r.json() as Promise<T>
}

export async function previewGet<T>(path: string): Promise<T> {
  const p = path.split('?')[0]
  if (p === '/v1/devices') return data<T>('devices.json')
  if (p === '/v1/stories') return data<T>('stories.json')
  if (p === '/v1/evaluation') return data<T>('evaluation.json')
  if (p === '/v1/agent') return AGENT_OFF as T
  const m = p.match(/^\/v1\/devices\/([^/]+)\/readiness$/)
  if (m) return data<T>(`readiness/${m[1]}.json`)
  return previewBlocked('This')
}

let plays = 0
export async function previewSession(device: string, story?: string): Promise<SessionInfo> {
  const id = story ?? STORY_FOR[device]
  if (!id) {
    if (device === 'skab-pump') {
      throw new PreviewOnly('The SKAB recordings are GPL-3.0 and not redistributed, so this device runs only on your computer. Its Readiness page shows the measured results.')
    }
    return previewBlocked('A live phone or webcam')
  }
  const s = await data<SessionInfo>(`sessions/${id}.json`)
  return { ...s, session_id: `${id}~${++plays}` }
}

/** The recorded ticks of a session, gzip-compressed on disk (some hosts decompress on the way, some do not). */
export async function previewTicks(sid: string): Promise<Tick[]> {
  const r = await fetch(`preview/ticks/${sid.split('~')[0]}.json.gz`)
  if (!r.ok) throw new Error(`Recording missing (${r.status})`)
  const buf = new Uint8Array(await r.arrayBuffer())
  const gz = buf[0] === 0x1f && buf[1] === 0x8b
  const text = gz
    ? await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).text()
    : new TextDecoder().decode(buf)
  return JSON.parse(text) as Tick[]
}

const pausedSids = new Set<string>()
export const previewPause = (sid: string, paused: boolean) => { if (paused) pausedSids.add(sid); else pausedSids.delete(sid) }
export const previewPaused = (sid: string) => pausedSids.has(sid)
