import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev: the API runs on :8000 (uv run uvicorn server.app:app --port 8000); Vite proxies /v1 (REST + WebSocket).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/v1': { target: 'http://127.0.0.1:8000', ws: true, changeOrigin: true } } },
  build: { outDir: 'dist', sourcemap: true },
})
