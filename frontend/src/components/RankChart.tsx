import { useState } from 'react'
import { ticks } from '../lib/format'
import { useWidth } from './LineChart'

export interface Row {
  key: string
  name: string
  color: string
  value: number
  interval?: [number, number]
  detail?: string
}

interface Props {
  rows: Row[]
  format: (v: number) => string
  /** Bars start at zero. Dots with intervals may start anywhere. */
  kind: 'bar' | 'dot'
  /** Reference line, e.g. "no difference". */
  reference?: { value: number; label: string }
  label: string
  nameWidth?: number
}

const ROW = 28
const BOTTOM = 24

/** Horizontal comparison of strategies: bars for amounts, dots with intervals for estimates. */
export function RankChart({ rows, format, kind, reference, label, nameWidth = 150 }: Props) {
  const [ref, width] = useWidth()
  const [hover, setHover] = useState<string | null>(null)
  const values = rows.flatMap((r) => [r.value, ...(r.interval ?? [])])
  if (reference) values.push(reference.value)
  let low = kind === 'bar' ? Math.min(0, ...values) : Math.min(...values)
  let high = Math.max(...values, kind === 'bar' ? 1e-9 : -Infinity)
  if (kind === 'dot') {
    const margin = (high - low) * 0.06 || 0.01
    low -= margin
    high += margin
  }
  const top = reference ? 22 : 6
  const left = Math.min(nameWidth, width * 0.42)
  const right = 64
  const inner = Math.max(1, width - left - right)
  const px = (v: number) => left + ((v - low) / Math.max(1e-12, high - low)) * inner
  const height = top + rows.length * ROW + BOTTOM
  const active = rows.find((r) => r.key === hover)

  return (
    <div className="chart" ref={ref}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={label}>
          {ticks(low, high, width < 420 ? 2 : 4).map((t) => (
            <g key={t}>
              <line className="grid" x1={px(t)} x2={px(t)} y1={top} y2={height - BOTTOM} />
              <text className="tick" x={px(t)} y={height - 6} textAnchor="middle">
                {format(t)}
              </text>
            </g>
          ))}
          {reference && (
            <g className="reference">
              <line
                x1={px(reference.value)}
                x2={px(reference.value)}
                y1={top - 6}
                y2={height - BOTTOM}
              />
              <text x={px(reference.value)} y={10} textAnchor="middle">
                {reference.label}
              </text>
            </g>
          )}
          {rows.map((r, i) => {
            const y = top + i * ROW + ROW / 2
            const end = px(r.value)
            const zero = px(Math.max(low, 0))
            const labelAt = r.interval ? Math.max(end, px(r.interval[1])) : Math.max(end, zero)
            return (
              <g
                key={r.key}
                className={`rank-row ${hover && hover !== r.key ? 'faded' : ''}`}
                tabIndex={0}
                aria-label={`${r.name}: ${format(r.value)}${r.detail ? `, ${r.detail}` : ''}`}
                onPointerEnter={() => setHover(r.key)}
                onPointerLeave={() => setHover(null)}
                onFocus={() => setHover(r.key)}
                onBlur={() => setHover(null)}
              >
                <rect x={0} y={y - ROW / 2} width={width} height={ROW} fill="transparent" />
                <text className="row-name" x={left - 12} y={y} dy="0.32em" textAnchor="end">
                  {r.name}
                </text>
                {kind === 'bar' ? (
                  <path d={bar(zero, end, y, 12)} fill={r.color} />
                ) : (
                  <>
                    {r.interval && (
                      <line
                        className="interval"
                        x1={px(r.interval[0])}
                        x2={px(r.interval[1])}
                        y1={y}
                        y2={y}
                        stroke={r.color}
                      />
                    )}
                    <circle className="point" cx={end} cy={y} r={5} fill={r.color} />
                  </>
                )}
                <text className="row-value" x={labelAt + 8} y={y} dy="0.32em">
                  {format(r.value)}
                </text>
              </g>
            )
          })}
        </svg>
      )}
      {active?.detail && (
        <div className="tooltip below" style={{ left }}>
          <div>
            <i style={{ background: active.color }} />
            <strong>{format(active.value)}</strong>
            <span>{active.name}</span>
          </div>
          <p>{active.detail}</p>
        </div>
      )}
    </div>
  )
}

/** Bar with a square baseline and a rounded data end, growing either way from zero. */
function bar(from: number, to: number, y: number, thickness: number): string {
  const length = Math.abs(to - from)
  if (length < 0.5) return `M${from},${y - thickness / 2}h1v${thickness}h-1z`
  const sign = Math.sign(to - from)
  const r = Math.min(4, length)
  const half = thickness / 2
  return (
    `M${from},${y - half}H${to - sign * r}` +
    `Q${to},${y - half} ${to},${y - half + r}V${y + half - r}` +
    `Q${to},${y + half} ${to - sign * r},${y + half}H${from}Z`
  )
}
