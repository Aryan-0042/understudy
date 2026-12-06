import { useState } from 'react'
import { type Theme, applyTheme, savedTheme } from '../theme'

export function ThemeToggle() {
  const [t, setT] = useState<Theme>(savedTheme)
  const next: Theme = t === 'dark' ? 'light' : 'dark'
  return (
    <button className="btn theme-btn" onClick={() => { applyTheme(next); setT(next) }}
      aria-label={`Switch to ${next} mode`} title={`Switch to ${next} mode`}>
      {next === 'light' ? 'Light' : 'Dark'}
    </button>
  )
}
