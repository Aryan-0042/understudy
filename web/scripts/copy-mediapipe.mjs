// Copy MediaPipe's WASM runtime from node_modules into public/ so the face tracker loads from this server, not a CDN.
import { cpSync, mkdirSync } from 'node:fs'
const src = 'node_modules/@mediapipe/tasks-vision/wasm'
const dst = 'public/mediapipe/wasm'
mkdirSync(dst, { recursive: true })
cpSync(src, dst, { recursive: true })
console.log(`copied ${src} -> ${dst}`)
