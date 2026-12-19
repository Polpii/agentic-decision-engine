import { describe, expect, it } from 'vitest'
import type { RunEvent, SystemGraph } from '../types'
import { compact, duration, percent, signed, ticks } from './format'
import { layoutGraph } from './layout'
import { buildModel, decisionAt, effectsAt, parseKey, spentAt } from './model'

const node = (id: string, layer: number) => ({
  id,
  name: id,
  kind: 'x',
  layer,
  group: null,
  tags: [],
  criticality: 0.5,
  buffer: 0,
})
const graph: SystemGraph = {
  name: 'g',
  domain: 'custom',
  nodes: [node('a-1', 0), node('b-1', 1), node('b-2', 1)],
  edges: [{ source: 'a-1', target: 'b-1', kind: 'x', propagation: 0.1, dependency: 0 }],
}

let seq = 0
const event = (type: string, step: number, epoch: number, rest = {}) =>
  ({ seq: seq++, t_ms: 0, type, step, epoch, ...rest }) as unknown as RunEvent
const act = (step: number, epoch: number, cost: number, ...keys: string[]) =>
  event('intervention', step, epoch, { cost, actions: keys.map(parseKey) })

const events = [
  event('run_started', 0, 0, {
    config: { steps: 4 },
    graph,
    hidden_edges: [['a-1', 'b-1']],
    action_names: {},
    failed_term: 'down',
  }),
  event('step', 0, 0),
  event('decision_started', 0, 0),
  event('tool_result', 0, 0, { agent: 'planner' }),
  act(0, 0, 5, 'isolate:a-1', 'harden:b-1'),
  event('step', 1, 0),
  event('step', 2, 0),
  event('decision_started', 2, 1),
  act(2, 1, 2, 'restore:b-2'),
]

describe('run model', () => {
  const model = buildModel(events)!

  it('needs the opening event', () => {
    expect(buildModel([])).toBeNull()
    expect(buildModel(events.slice(1))).toBeNull()
  })
  it('groups events by decision', () => {
    expect(model.decisions).toHaveLength(2)
    expect(model.decisions[0]!.activity).toHaveLength(1)
    expect(decisionAt(model, 1)!.epoch).toBe(0)
    expect(decisionAt(model, 2)!.epoch).toBe(1)
    expect(model.hidden.has('a-1>b-1')).toBe(true)
  })
  it('ends isolation at the next decision but keeps hardening', () => {
    expect([...effectsAt(model, 1).keys()]).toEqual(['a-1', 'b-1'])
    expect([...effectsAt(model, 2).keys()]).toEqual(['b-1', 'b-2'])
  })
  it('adds up spending', () => {
    expect(spentAt(model, 1)).toBe(5)
    expect(spentAt(model, 2)).toBe(7)
  })
})

describe('layout', () => {
  it('is deterministic, bounded and ordered by layer', () => {
    const first = layoutGraph(graph)
    expect(layoutGraph(graph)).toEqual(first)
    for (const p of first.values()) {
      expect(p.x).toBeGreaterThanOrEqual(0)
      expect(p.x).toBeLessThanOrEqual(1)
    }
    expect(first.get('a-1')!.x).toBeLessThan(first.get('b-1')!.x)
  })
})

describe('formatting', () => {
  it('writes numbers for people', () => {
    expect(percent(0.1234, 1)).toBe('12.3%')
    expect(signed(-0.5, 1)).toBe('−0.5')
    expect(signed(0, 1)).toBe('0.0')
    expect(compact(1284)).toBe('1,284')
    expect(compact(122_900)).toBe('122.9K')
    expect(duration(0.2)).toBe('<1 ms')
    expect(duration(2900)).toBe('2.9 s')
    expect(duration(649_600)).toBe('11 min')
  })
  it('picks round ticks that include zero', () => {
    expect(ticks(0, 1)).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(ticks(-0.1, 0.1, 4)).toContain(0)
    expect(ticks(1, 1)).toEqual([1])
  })
})
