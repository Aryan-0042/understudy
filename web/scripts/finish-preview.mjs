// After `vite build --mode preview`: add the recorded runs and drop what the preview does not use.
import { cpSync, existsSync, rmSync } from 'node:fs'

const out = new URL('../dist-preview/', import.meta.url)
if (!existsSync(new URL('../preview-data/devices.json', import.meta.url))) {
  console.error('web/preview-data is missing: run scripts/record_preview.py first')
  process.exit(1)
}
cpSync(new URL('../preview-data/', import.meta.url), new URL('preview/', out), { recursive: true })
rmSync(new URL('mediapipe/', out), { recursive: true, force: true })   // the face tracker runs only with a live webcam
console.log('preview ready in web/dist-preview')
