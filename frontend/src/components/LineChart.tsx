import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { ticks } from '../lib/format'

export interface Series {
  key: string
  name: string
  color: string
  values: (number | null)[]
  /** Dashed series are predictions, never measurements. */
  predicted?: boolean
  area?: boolean
}

export interface Band {
  from: number
  low: number[]
  high: number[]
}

export interface Marker {
  x: number
  label: string
  kind: 'decision' | 'shock'
}

interface Props {
  series: Series[]
  /** Positions on the horizontal axis, one per value. */
  x: number[]
  xLabel: string
  xTicks?: number[]
  formatX?: (x: number) => string
  formatY: (y: number) => string
  min?: number
  max?: number
  height?: number
  band?: Band
  markers?: Marker[]
  playhead?: number
  onSeek?: (x: number) => void
  endLabels?: boolean
  label: string
  footer?: ReactNode
}

const LEFT = 42
const TOP = 12
const BOTTOM = 24

export function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    if (!ref.current) return
    const observer = new ResizeObserver(([e]) => e && setWidth(e.contentRect.width))
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}

/** Line chart with a crosshair that reads every series at once. */
export function LineChart({
  series,
  x,
  xLabel,
  xTicks,
  formatX = String,
  formatY,
  min = 0,
  max = 1,
  height = 190,
  band,
  markers = [],
  playhead,
  onSeek,
  endLabels = false,
  label,
}: Props) {
  const [ref, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)
  const clip = useId()
  const right = endLabels ? 118 : 14
  const first = x[0] ?? 0
  const last = x.at(-1) ?? 1
  const innerWidth = Math.max(1, width - LEFT - right)
  const innerHeight = height - TOP - BOTTOM
  const px = (v: number) => LEFT + ((v - first) / Math.max(1e-9, last - first)) * innerWidth
  const py = (v: number) => TOP + (1 - (v - min) / Math.max(1e-9, max - min)) * innerHeight

  const nearest = (clientX: number, box: DOMRect) => {
    const value = first + ((clientX - box.left - LEFT) / innerWidth) * (last - first)
    let best = 0
    x.forEach((v, i) => {
      if (Math.abs(v - value) < Math.abs((x[best] ?? 0) - value)) best = i
    })
    return best
  }
  const line = (values: (number | null)[]) => {
    let open = false
    return values
      .map((v, i) => {
        if (v === null || x[i] === undefined) {
          open = false
          return ''
        }
        const command = open ? 'L' : 'M'
        open = true
        return `${command}${px(x[i])},${py(v)}`
      })
      .join('')
  }
  const shown = hover === null ? undefined : x[hover]
  const rows = series
    .map((s) => ({ ...s, value: hover === null ? null : (s.values[hover] ?? null) }))
    .filter((s) => s.value !== null)
  const note = markers.filter((m) => m.x === shown)

  return (
    <div className="chart" ref={ref}>
      {width > 0 && (
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={label}
          className={onSeek ? 'seekable' : undefined}
          onPointerMove={(e) => {
            const index = nearest(e.clientX, e.currentTarget.getBoundingClientRect())
            setHover(index)
            if (onSeek && e.buttons === 1) onSeek(x[index] ?? 0)
          }}
          onPointerLeave={() => setHover(null)}
          onPointerDown={(e) => {
            const index = nearest(e.clientX, e.currentTarget.getBoundingClientRect())
            onSeek?.(x[index] ?? 0)
          }}
        >
          <defs>
            <clipPath id={clip}>
              <rect x={LEFT} y={TOP - 4} width={innerWidth + 8} height={innerHeight + 8} />
            </clipPath>
          </defs>
          {ticks(min, max).map((t) => (
            <g key={t}>
              <line className="grid" x1={LEFT} x2={width - right} y1={py(t)} y2={py(t)} />
              <text className="tick" x={LEFT - 8} y={py(t)} dy="0.32em" textAnchor="end">
                {formatY(t)}
              </text>
            </g>
          ))}
          {(xTicks ?? ticks(first, last, 6)).map((t) => (
            <text key={t} className="tick" x={px(t)} y={height - 6} textAnchor="middle">
              {formatX(t)}
            </text>
          ))}
          {markers.map((m, i) =>
            m.kind === 'decision' ? (
              <line
                key={i}
                className="decision-mark"
                x1={px(m.x)}
                x2={px(m.x)}
                y1={TOP}
                y2={TOP + innerHeight}
              />
            ) : (
              <path
                key={i}
                className="shock-mark"
                d={`M${px(m.x)},${TOP - 6}l5,6l-5,6l-5,-6z`}
              />
            ),
          )}
          <g clipPath={`url(#${clip})`}>
            {band && band.low.length > 1 && (
              <path
                className="band"
                d={`M${band.high.map((v, i) => `${px(band.from + i)},${py(v)}`).join('L')}L${band.low
                  .map((v, i) => `${px(band.from + i)},${py(v)}`)
                  .reverse()
                  .join('L')}Z`}
              />
            )}
            {series.map((s) => (
              <g key={s.key}>
                {s.area && (
                  <path
                    d={`${line(s.values)}L${px(x[lastIndex(s.values)] ?? first)},${py(min)}L${px(first)},${py(min)}Z`}
                    fill={s.color}
                    opacity={0.1}
                  />
                )}
                <path
                  className={s.predicted ? 'series predicted' : 'series'}
                  d={line(s.values)}
                  stroke={s.color}
                />
              </g>
            ))}
          </g>
          {playhead !== undefined && (
            <g className="playhead" transform={`translate(${px(playhead)},0)`}>
              <line y1={TOP - 6} y2={TOP + innerHeight} />
              <circle cy={TOP - 6} r={4} />
            </g>
          )}
          {endLabels && <EndLabels series={series} x={x} px={px} py={py} />}
          {shown !== undefined && hover !== playhead && (
            <line
              className="crosshair"
              x1={px(shown)}
              x2={px(shown)}
              y1={TOP}
              y2={TOP + innerHeight}
            />
          )}
          {rows.map((s) => (
            <circle
              key={s.key}
              className="point"
              cx={px(shown ?? 0)}
              cy={py(s.value ?? 0)}
              r={4.5}
              fill={s.color}
            />
          ))}
        </svg>
      )}
      {shown !== undefined && rows.length > 0 && (
        <div
          className="tooltip"
          style={
            px(shown) > width / 2 ? { right: width - px(shown) + 12 } : { left: px(shown) + 12 }
          }
        >
          <header>
            {xLabel} {formatX(shown)}
          </header>
          {rows.map((s) => (
            <div key={s.key}>
              <i style={{ background: s.color }} />
              <strong>{formatY(s.value ?? 0)}</strong>
              <span>{s.name}</span>
            </div>
          ))}
          {note.map((m, i) => (
            <p key={i}>{m.label}</p>
          ))}
        </div>
      )}
    </div>
  )
}

const lastIndex = (values: (number | null)[]) => values.findLastIndex((v) => v !== null)

/** Names at line ends, pushed apart and tied to their line by a thin leader when moved. */
function EndLabels({
  series,
  x,
  px,
  py,
}: {
  series: Series[]
  x: number[]
  px: (v: number) => number
  py: (v: number) => number
}) {
  const ends = series
    .map((s) => {
      const i = lastIndex(s.values)
      return { ...s, i, y: i < 0 ? 0 : py(s.values[i] ?? 0) }
    })
    .filter((s) => s.i >= 0)
    .sort((a, b) => a.y - b.y)
  let floor = -Infinity
  return ends.map((s) => {
    const y = Math.max(s.y, floor + 15)
    floor = y
    const left = px(x[s.i] ?? 0)
    return (
      <g key={s.key}>
        <path className="leader" d={`M${left + 4},${s.y}L${left + 12},${y}`} />
        <circle cx={left + 16} cy={y} r={3} fill={s.color} />
        <text className="end-label" x={left + 23} y={y} dy="0.32em">
          {s.name}
        </text>
      </g>
    )
  })
}

export function Legend({ items }: { items: { name: string; color: string; predicted?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((s) => (
        <span key={s.name}>
          <i
            className={s.predicted ? 'line predicted' : 'line'}
            style={s.predicted ? undefined : { background: s.color }}
          />
          {s.name}
        </span>
      ))}
    </div>
  )
}
