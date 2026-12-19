import { useEffect, type ReactNode } from 'react'

export interface Sheet {
  key: string
  title: string
  /** Marks the entry as waiting for the user. */
  alert?: boolean
  wide?: boolean
  body: ReactNode
}

/** A full-window canvas, a time bar, and one drawer that stays closed until it is asked for. */
export function Screen({
  sheets,
  open,
  onOpen,
  visible,
  transport,
  children,
}: {
  sheets: Sheet[]
  open: string | null
  onOpen: (key: string | null) => void
  visible: boolean
  transport: ReactNode
  children: ReactNode
}) {
  const sheet = sheets.find((s) => s.key === open)
  useEffect(() => {
    if (!sheet || !visible) return
    const close = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]')) onOpen(null)
    }
    addEventListener('keydown', close)
    return () => removeEventListener('keydown', close)
  }, [sheet, visible, onOpen])

  return (
    <main className="screen">
      <div className="canvas">{children}</div>
      {sheet && (
        <aside className={`drawer ${sheet.wide ? 'wide' : ''}`} aria-label={sheet.title}>
          <header>
            <h2>{sheet.title}</h2>
            <button className="close" onClick={() => onOpen(null)} aria-label="Close">
              ×
            </button>
          </header>
          <div className="drawer-body" key={sheet.key}>
            {sheet.body}
          </div>
        </aside>
      )}
      <footer className="dock">
        {transport}
        <nav className="menu" aria-label="Panels">
          {sheets.map((s) => (
            <button
              key={s.key}
              aria-expanded={s === sheet}
              onClick={() => onOpen(s === sheet ? null : s.key)}
            >
              {s.title}
              {s.alert && <i className="alert-dot" aria-label="Needs you" />}
            </button>
          ))}
        </nav>
      </footer>
    </main>
  )
}
