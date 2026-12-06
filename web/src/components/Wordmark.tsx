export function Wordmark({ onClick }: { onClick?: () => void }) {
  return (
    <div className="wordmark" onClick={onClick} role="link" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && onClick?.()}>
      <svg width="24" height="24" viewBox="0 0 16 16" aria-hidden="true">
        <rect width="16" height="16" rx="3" fill="#3b82f6" />
        <path d="M3 10.5h2.6l2-5.5 2 5.5H13" stroke="#05070a" strokeWidth="1.8" fill="none" strokeLinejoin="round" />
      </svg>
      Understudy
    </div>
  )
}
