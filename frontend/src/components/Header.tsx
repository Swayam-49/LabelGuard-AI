interface HeaderProps {
  showNewInspectionAction: boolean
  disableNewInspection: boolean
  onNewInspection: () => void
}

export function Header({
  showNewInspectionAction,
  disableNewInspection,
  onNewInspection,
}: HeaderProps) {
  return (
    <header className="app-header">
      <div className="header-inner">
        <div className="header-brand">
          <svg
            className="brand-mark"
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.75"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <rect x="4" y="3" width="16" height="18" rx="2" />
            <line x1="8" y1="8" x2="16" y2="8" />
            <line x1="8" y1="12" x2="13" y2="12" />
            <polyline points="9 16 11 18 15 14" />
          </svg>
          <span className="header-wordmark">LabelGuard</span>
        </div>
        {showNewInspectionAction && (
          <button
            type="button"
            className="btn-secondary btn-header-action"
            onClick={onNewInspection}
            disabled={disableNewInspection}
          >
            New inspection
          </button>
        )}
      </div>
    </header>
  )
}
