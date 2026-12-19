import { useEffect, useMemo, useRef, useState } from 'react'
import { percent } from '../lib/format'
import { layoutGraph } from '../lib/layout'
import { effectsAt, type RunModel } from '../lib/model'
import type { AuditReport, GraphNode } from '../types'

export type Lens = 'truth' | 'operator'

interface Props {
  model: RunModel
  step: number
  lens: Lens
  /** Shows the probability of being reached by an attack instead of the mission. */
  audit?: AuditReport | null
  selected?: string | null
  onSelect?: (id: string | null) => void
  label: string
}

/** Belief ramp: one red hue, from near-surface (unlikely) to bright (certain). */
const BELIEF = ['#232a36', '#48303a', '#73383f', '#a33c42', '#dc3c3d']
export const beliefColor = (p: number) =>
  BELIEF[Math.min(BELIEF.length - 1, Math.floor(p * BELIEF.length))] ?? BELIEF[0]!

export function nodeStatus(failed: boolean, service: number) {
  if (failed) return 'failed'
  return service < 0.8 ? 'degraded' : 'healthy'
}

function useSize() {
  const ref = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setSize({ width: entry.contentRect.width, height: entry.contentRect.height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, size] as const
}

export function NetworkGraph({
  model,
  step,
  lens,
  audit = null,
  selected = null,
  onSelect,
  label,
}: Props) {
  const [ref, { width, height }] = useSize()
  const [hovered, setHovered] = useState<string | null>(null)
  const points = useMemo(() => layoutGraph(model.graph), [model.graph])
  const effects = useMemo(() => effectsAt(model, step), [model, step])
  const frame = model.steps[Math.min(step, model.steps.length - 1)]
  const focus = hovered ?? selected

  const near = useMemo(() => {
    if (!focus) return null
    const ids = new Set([focus])
    for (const e of model.graph.edges) {
      if (e.source === focus) ids.add(e.target)
      if (e.target === focus) ids.add(e.source)
    }
    return ids
  }, [focus, model.graph])

  // Nodes grow with the window and shrink when there are many of them.
  const scale = Math.max(0.55, Math.min(1.5, width / 900, height / 480))
  const pad = 44 * scale
  const crowd = Math.sqrt(32 / model.graph.nodes.length)
  const base = 9 * scale * Math.min(1.15, crowd)
  const radius = (n: GraphNode) => base * (0.75 + 0.75 * n.criticality)
  const at = (id: string) => {
    const p = points.get(id) ?? { x: 0, y: 0 }
    return { x: pad + p.x * (width - 2 * pad), y: pad + p.y * (height - 2 * pad - 12) }
  }
  const failedAt = (id: string) => frame?.failed[model.index.get(id) ?? -1] === 1
  const beliefAt = (id: string) => frame?.belief[model.index.get(id) ?? -1] ?? 0
  const origin = focus ? model.index.get(focus) : undefined
  const riskAt = (i: number) =>
    (origin === undefined ? audit?.nodes[i]?.exposure : audit?.reach[origin]?.[i]) ?? 0
  const threatens = (id: string) => (lens === 'truth' ? failedAt(id) : beliefAt(id) > 0.5)

  return (
    <div className="graph" ref={ref}>
      {width > 0 && frame && (
        <svg
          width={width}
          height={height}
          role="group"
          aria-label={label}
          onClick={() => onSelect?.(null)}
        >
          <g>
            {model.graph.edges.map((e) => {
              const key = `${e.source}>${e.target}`
              const unknown = model.hidden.has(key)
              if (unknown && lens === 'operator') return null
              const a = at(e.source)
              const b = at(e.target)
              const active =
                !audit &&
                threatens(e.source) &&
                !threatens(e.target) &&
                !effects.get(e.source)?.has('isolate') &&
                !effects.get(e.target)?.has('isolate')
              const related = focus && (e.source === focus || e.target === focus)
              const bend = (b.x - a.x) * 0.4 || 24
              const state = [
                'edge',
                active && 'active',
                unknown && 'unknown',
                related && 'related',
                focus && !related && 'faded',
              ]
              return (
                <path
                  key={key}
                  className={state.filter(Boolean).join(' ')}
                  d={`M${a.x},${a.y}C${a.x + bend},${a.y} ${b.x - bend},${b.y} ${b.x},${b.y}`}
                />
              )
            })}
          </g>
          {model.graph.nodes.map((n, i) => {
            const { x, y } = at(n.id)
            const r = radius(n)
            const failed = frame.failed[i] === 1
            const status = nodeStatus(failed, frame.service[i] ?? 1)
            const belief = frame.belief[i] ?? 0
            const own = audit ? undefined : effects.get(n.id)
            const risk = riskAt(i)
            const truth = lens === 'truth' && !audit
            const description = audit
              ? `${n.name}, reached with probability ${percent(risk)}`
              : lens === 'truth'
                ? `${n.name}, ${status === 'failed' ? model.failedTerm : status}`
                : `${n.name}, ${percent(belief)} believed ${model.failedTerm}`
            const showName = audit
              ? focus === n.id || (focus && risk >= 0.2)
              : focus === n.id || (near?.has(n.id) && near.size < 9)
            return (
              <g
                key={n.id}
                className={`node ${!audit && near && !near.has(n.id) ? 'faded' : ''}`}
                transform={`translate(${x},${y})`}
                tabIndex={onSelect ? 0 : undefined}
                role={onSelect ? 'button' : 'img'}
                aria-label={description}
                onPointerEnter={() => setHovered(n.id)}
                onPointerLeave={() => setHovered(null)}
                onFocus={() => setHovered(n.id)}
                onBlur={() => setHovered(null)}
                onClick={(event) => {
                  event.stopPropagation()
                  onSelect?.(n.id)
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault()
                    onSelect?.(n.id)
                  }
                }}
              >
                <title>{description}</title>
                <circle r={Math.max(r + 4, 14)} fill="transparent" />
                {truth && failed && <circle className="pulse" r={r} />}
                {own?.has('isolate') && <circle className="isolated" r={r + 4 * scale} />}
                <circle
                  className={truth ? `body ${status}` : 'body belief'}
                  r={r}
                  style={truth ? undefined : { fill: beliefColor(audit ? risk : belief) }}
                />
                {truth && failed && (
                  <path
                    className="cross"
                    d={`M${-r * 0.35},${-r * 0.35}L${r * 0.35},${r * 0.35}M${r * 0.35},${-r * 0.35}L${-r * 0.35},${r * 0.35}`}
                  />
                )}
                {truth && status === 'degraded' && (
                  <path className="dash" d={`M${-r * 0.4},0H${r * 0.4}`} />
                )}
                {!audit && lens === 'operator' && frame.reading[i] === -1 && (
                  <text className="glyph" dy="0.35em">
                    ?
                  </text>
                )}
                {own && <Badges kinds={[...own]} r={r} scale={scale} />}
                {selected === n.id && <circle className="selected" r={r + 8} />}
                {showName && (
                  <text className="name" y={r + 16}>
                    {n.name}
                    {audit && focus !== n.id && ` ${percent(risk)}`}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}

const BADGE: Record<string, string> = {
  harden: 'M0,-4L3.6,-2.4V0.6C3.6,2.6 1.8,3.8 0,4.4C-1.8,3.8 -3.6,2.6 -3.6,0.6V-2.4Z',
  restore: 'M-1.2,-4H1.2V-1.2H4V1.2H1.2V4H-1.2V1.2H-4V-1.2H-1.2Z',
  backup: 'M-4,-3.4H4V-0.6H-4ZM-4,0.6H4V3.4H-4Z',
  inspect: 'M-0.6,-3.6A3,3 0 1 1 -0.61,-3.6ZM1.4,1.6L4,4.2',
}

function Badges({ kinds, r, scale }: { kinds: string[]; r: number; scale: number }) {
  return kinds
    .filter((k) => k in BADGE)
    .map((k, i) => (
      <g
        key={k}
        className="badge"
        transform={`translate(${r * 0.8 + i * 13 * scale},${-r * 0.8 - 3 * scale}) scale(${scale})`}
      >
        <circle r={7} />
        <path d={BADGE[k]} className={k === 'inspect' ? 'stroke' : undefined} />
      </g>
    ))
}

export function ActionGlyph({ type }: { type: string }) {
  return (
    <svg className="action-glyph" viewBox="-7 -7 14 14" aria-hidden="true">
      {type === 'isolate' ? (
        <circle r="4.6" className="isolated" />
      ) : (
        <path d={BADGE[type]} className={type === 'inspect' ? 'stroke' : undefined} />
      )}
    </svg>
  )
}

export function GraphLegend({ lens, failedTerm }: { lens: Lens; failedTerm: string }) {
  if (lens === 'operator') {
    return (
      <div className="legend">
        <span>
          Believed {failedTerm}
          <i className="ramp" aria-hidden="true">
            {BELIEF.map((c) => (
              <b key={c} style={{ background: c }} />
            ))}
          </i>
          0 to 100%
        </span>
        <span>
          <i className="dot question">?</i>No sensor data
        </span>
      </div>
    )
  }
  return (
    <div className="legend">
      <span>
        <i className="dot healthy" />
        Healthy
      </span>
      <span>
        <i className="dot degraded">–</i>Degraded
      </span>
      <span>
        <i className="dot failed">×</i>
        {failedTerm[0]?.toUpperCase() + failedTerm.slice(1)}
      </span>
      <span>
        <i className="ring" />
        Isolated
      </span>
      <span>
        <i className="line dashed" />
        Link unknown to the agents
      </span>
      <span>
        <i className="line hot" />
        Spreading
      </span>
    </div>
  )
}
