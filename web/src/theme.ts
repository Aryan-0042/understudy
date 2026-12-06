// Dark (default, like the SNH'26 site) or light. Remembered per browser; storage may be unavailable, which is fine.
export type Theme = 'dark' | 'light'
const KEY = 'understudy.theme'

export function savedTheme(): Theme {
  try { return localStorage.getItem(KEY) === 'light' ? 'light' : 'dark' } catch { return 'dark' }
}

export function applyTheme(t: Theme): void {
  document.documentElement.dataset.theme = t
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'light' ? '#f5f5f0' : '#0a0a0a')
  try { localStorage.setItem(KEY, t) } catch { /* not remembered, still applied */ }
}
