import { duration } from '../lib/format'
import type { Decision } from '../lib/model'
import type { RunEvent } from '../types'

export const AGENT_NAME: Record<string, string> = {
  risk_analyst: 'Risk analyst',
  simulation: 'Simulation agent',
  planner: 'Planner',
  policy_verifier: 'Policy verifier',
  arbiter: 'Arbiter',
  single_agent: 'Single agent',
  llm_only: 'Reasoner',
}

const TOOL_NAME: Record<string, string> = {
  get_situation: 'Read situation',
  rank_risk: 'Rank risk',
  trace_cascade: 'Trace cascade',
  screen_interventions: 'Screen interventions',
  simulate_plans: 'Simulate plans',
  run_optimizer: 'Run optimiser',
  check_policy: 'Check policy',
}

interface Group {
  agent: string
  events: RunEvent[]
}

/** Agent work for one decision, grouped by agent in the order it happened. */
export function ActivityFeed({ decision, family }: { decision: Decision; family: string }) {
  const groups: Group[] = []
  for (const e of decision.activity) {
    if (!('agent' in e)) continue
    const last = groups.at(-1)
    if (last?.agent === e.agent) last.events.push(e)
    else groups.push({ agent: e.agent, events: [e] })
  }
  if (groups.length === 0) {
    return (
      <p className="empty">
        {family === 'agentic' || family === 'hybrid'
          ? 'Agents have not started yet.'
          : 'This strategy is an algorithm. It decides without agents.'}
      </p>
    )
  }
  let order = 0
  return (
    <ol className="feed" key={decision.epoch}>
      {groups.map((g, i) => {
        const finished = g.events.find((e) => e.type === 'agent_finished')
        return (
          <li key={i} className="agent">
            <header style={{ animationDelay: `${order++ * 70}ms` }}>
              <strong>{AGENT_NAME[g.agent] ?? g.agent}</strong>
              {finished?.type === 'agent_finished' && (
                <time>
                  {duration(finished.latency_ms)}
                  {finished.usage.llm_calls > 0 &&
                    `, ${finished.usage.input_tokens + finished.usage.output_tokens} tokens`}
                </time>
              )}
            </header>
            <ul>
              {g.events.map((e) => {
                const line = describe(e)
                return (
                  line && (
                    <li
                      key={e.seq}
                      className={line.tone}
                      style={{ animationDelay: `${order++ * 70}ms` }}
                    >
                      {line.title && <b>{line.title}</b>}
                      <span>{line.text}</span>
                      {line.time !== undefined && <time>{duration(line.time)}</time>}
                    </li>
                  )
                )
              })}
            </ul>
          </li>
        )
      })}
    </ol>
  )
}

function describe(
  e: RunEvent,
): { title?: string; text: string; tone: string; time?: number } | null {
  switch (e.type) {
    case 'tool_result':
      return {
        title: TOOL_NAME[e.tool] ?? e.tool,
        text: e.summary,
        tone: e.ok ? 'tool' : 'tool bad',
        time: e.latency_ms,
      }
    case 'agent_finished':
      if (!e.ok) return { title: 'No valid answer', text: e.error ?? '', tone: 'bad' }
      return e.summary ? { text: e.summary, tone: 'says' } : null
    case 'verification': {
      const denied = e.verdict.findings.filter((f) => f.effect === 'deny')
      return e.verdict.allowed
        ? {
            title: 'Plan verified',
            text: `${e.verdict.rules_checked} rules checked on fresh simulations`,
            tone: 'good',
          }
        : {
            title: 'Plan sent back',
            text: denied.map((f) => f.description).join(' '),
            tone: 'bad',
          }
    }
    case 'arbitration':
      return {
        title: e.source === 'planner' ? 'Planner confirmed' : 'Better plan selected',
        text: `${e.options.length} policy-compliant options compared on 512 fresh simulations`,
        tone: 'good',
      }
    default:
      return null
  }
}
