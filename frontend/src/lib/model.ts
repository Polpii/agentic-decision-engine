import type {
  Action,
  ClosedEvent,
  Metrics,
  MissionConfig,
  RunEvent,
  StepEvent,
  SystemGraph,
} from '../types'

type Of<T extends RunEvent['type']> = Extract<RunEvent, { type: T }>

/** One decision point: everything between two executions. */
export interface Decision {
  epoch: number
  step: number
  activity: RunEvent[]
  started?: Of<'decision_started'>
  proposal?: Of<'proposal'>
  verdict?: Of<'policy_verdict'>
  corrected?: Of<'plan_corrected'>
  approvalAsked?: Of<'approval_required'>
  approval?: Of<'approval_decided'>
  intervention?: Of<'intervention'>
}

export interface RunModel {
  config: MissionConfig
  graph: SystemGraph
  index: Map<string, number>
  hidden: Set<string>
  actionNames: Record<string, string>
  failedTerm: string
  steps: StepEvent[]
  decisions: Decision[]
  shocks: Of<'shock'>[]
  metrics?: Metrics
  closed?: ClosedEvent
}

const ACTIVITY = new Set<RunEvent['type']>([
  'agent_started',
  'tool_call',
  'tool_result',
  'agent_finished',
  'verification',
  'arbitration',
])

/** Folds the event log of a run into what the interface displays. */
export function buildModel(events: RunEvent[], closed?: ClosedEvent): RunModel | null {
  const first = events[0]
  if (first?.type !== 'run_started') return null
  const model: RunModel = {
    config: first.config,
    graph: first.graph,
    index: new Map(first.graph.nodes.map((n, i) => [n.id, i])),
    hidden: new Set(first.hidden_edges.map(([s, t]) => `${s}>${t}`)),
    actionNames: first.action_names,
    failedTerm: first.failed_term,
    steps: [],
    decisions: [],
    shocks: [],
    closed,
  }
  for (const e of events) {
    if (e.type === 'step') model.steps.push(e)
    else if (e.type === 'shock') model.shocks.push(e)
    else if (e.type === 'run_finished') model.metrics = e.metrics
    else if (e.type === 'decision_started') {
      model.decisions.push({ epoch: e.epoch, step: e.step, activity: [], started: e })
    }
    const current = model.decisions.at(-1)
    if (!current) continue
    if (ACTIVITY.has(e.type)) current.activity.push(e)
    else if (e.type === 'proposal') current.proposal = e
    else if (e.type === 'policy_verdict') current.verdict = e
    else if (e.type === 'plan_corrected') current.corrected = e
    else if (e.type === 'approval_required') current.approvalAsked = e
    else if (e.type === 'approval_decided') current.approval = e
    else if (e.type === 'intervention') current.intervention = e
  }
  return model
}

/** The decision in force at a step. */
export function decisionAt(model: RunModel, step: number): Decision | undefined {
  return model.decisions.findLast((d) => d.step <= step)
}

/** Interventions acting on each node at a step. Hardening and backups are permanent. */
export function effectsAt(model: RunModel, step: number): Map<string, Set<Action['type']>> {
  const out = new Map<string, Set<Action['type']>>()
  const current = decisionAt(model, step)
  for (const d of model.decisions) {
    if (d.step > step) break
    for (const a of d.intervention?.actions ?? []) {
      const permanent = a.type === 'harden' || a.type === 'backup'
      if (permanent || d === current) {
        out.set(a.target, (out.get(a.target) ?? new Set()).add(a.type))
      }
    }
  }
  return out
}

export function spentAt(model: RunModel, step: number): number {
  return model.decisions
    .filter((d) => d.step <= step)
    .reduce((sum, d) => sum + (d.intervention?.cost ?? 0), 0)
}

export function parseKey(key: string): Action {
  const cut = key.indexOf(':')
  return { type: key.slice(0, cut) as Action['type'], target: key.slice(cut + 1) }
}
