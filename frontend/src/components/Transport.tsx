import type { Playback } from '../hooks/useRun'

export interface Mark {
  step: number
  kind: 'decision' | 'shock'
  label: string
}

/** Play, scrub and speed controls shared by the mission and comparison views. */
export function Transport({
  playback,
  step,
  total,
  waiting = false,
  marks = [],
}: {
  playback: Playback
  step: number
  total: number
  waiting?: boolean
  marks?: Mark[]
}) {
  return (
    <div className="transport">
      <button
        className="play"
        onClick={playback.toggle}
        aria-label={playback.playing ? 'Pause' : step >= total ? 'Play again' : 'Play'}
      >
        <svg viewBox="0 0 16 16" aria-hidden="true">
          {playback.playing ? (
            <path d="M4 3h3v10H4zM9 3h3v10H9z" />
          ) : (
            <path d="M4.5 2.5v11l9-5.5z" />
          )}
        </svg>
      </button>
      <div className="track">
        {total > 0 &&
          marks.map((m) => (
            <i
              key={`${m.kind}-${m.step}-${m.label}`}
              className={m.kind}
              title={m.label}
              style={{ '--at': m.step / total } as React.CSSProperties}
            />
          ))}
        <input
          type="range"
          min={0}
          max={total}
          value={step}
          aria-label="Step"
          style={{ '--share': `${total ? (step / total) * 100 : 0}%` } as React.CSSProperties}
          onChange={(e) => playback.seek(Number(e.target.value))}
        />
      </div>
      <output>{waiting ? 'Waiting for approval' : `Step ${step} of ${total}`}</output>
      <div className="segmented small" role="group" aria-label="Speed">
        {[1, 2, 4].map((s) => (
          <button key={s} aria-pressed={playback.speed === s} onClick={() => playback.setSpeed(s)}>
            {s}×
          </button>
        ))}
      </div>
    </div>
  )
}
