export type ActionType = 'isolate' | 'harden' | 'restore' | 'backup' | 'inspect'

export interface Action {
  type: ActionType
  target: string
}

export interface GraphNode {
  id: string
  name: string
  kind: string
  layer: number
  group: string | null
  tags: string[]
  criticality: number
  buffer: number
}

export interface GraphEdge {
  source: string
  target: string
  kind: string
  propagation: number
  dependency: number
}

export interface SystemGraph {
  name: string
  domain: string
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export interface Constraints {
  total_budget: number
  max_actions: number
  max_isolations: number
  max_availability_sacrifice: number
}

export interface MissionConfig {
  environment: string
  size: number
  seed: number
  uncertainty: number
  steps: number
  epoch_len: number
  strategy: string
  reasoner?: string
  constraints: Constraints
  auto_approve: boolean
  graph?: SystemGraph | null
  initial_failures?: string[]
}

export interface Finding {
  rule: string
  effect: 'deny' | 'require_approval' | 'warn'
  description: string
  action: string | null
}

export interface Verdict {
  allowed: boolean
  requires_approval: boolean
  findings: Finding[]
  rules_checked: number
}

export interface Usage {
  llm_calls: number
  input_tokens: number
  output_tokens: number
  cost_usd: number
}

export interface Metrics {
  loss: number
  failed_share: number
  peak_failed_share: number
  availability: number
  final_availability: number
  spent: number
  decisions: number
  actions: number
  violations_proposed: number
  plans_corrected: number
  approvals_requested: number
  decision_latency_ms: number
  rollouts: number
  usage: Usage
}

export interface PlanSummary {
  actions: string[]
  cost: number
  n_sims: number
  risk: number
  availability: number
  objective: number
}

export interface Forecast {
  from_step: number
  availability_mean: number[]
  availability_p10: number[]
  availability_p90: number[]
  waiting_mean: number[]
}

interface Base {
  seq: number
  step: number
  epoch: number
  t_ms: number
}

export interface StepEvent extends Base {
  type: 'step'
  failed: number[]
  service: number[]
  belief: number[]
  reading: number[]
  failed_share: number
  availability: number
  believed_failed_share: number
}

export type RunEvent =
  | StepEvent
  | (Base & {
      type: 'run_started'
      config: MissionConfig
      graph: SystemGraph
      hidden_edges: [string, string][]
      action_names: Record<string, string>
      failed_term: string
    })
  | (Base & { type: 'shock'; label: string; targets: string[] })
  | (Base & {
      type: 'decision_started'
      strategy: string
      allowance: number
      remaining_budget: number
    })
  | (Base & { type: 'agent_started'; agent: string })
  | (Base & { type: 'tool_call'; agent: string; tool: string; args: Record<string, unknown> })
  | (Base & {
      type: 'tool_result'
      agent: string
      tool: string
      ok: boolean
      summary: string
      latency_ms: number
    })
  | (Base & {
      type: 'agent_finished'
      agent: string
      ok: boolean
      error: string | null
      summary: string | null
      usage: Usage
      latency_ms: number
    })
  | (Base & {
      type: 'verification'
      agent: string
      revision: number
      plan: string[]
      verdict: Verdict
    })
  | (Base & {
      type: 'arbitration'
      agent: string
      source: string
      options: PlanSummary[]
      chosen: string[]
    })
  | (Base & {
      type: 'proposal'
      actions: Action[]
      rationale: string
      rollouts: number
      latency_ms: number
    })
  | (Base & { type: 'policy_verdict'; plan: string[]; verdict: Verdict })
  | (Base & { type: 'plan_corrected'; plan: string[]; verdict: Verdict })
  | (Base & { type: 'approval_required'; plan: Action[]; reasons: Finding[]; cost: number })
  | (Base & {
      type: 'approval_decided'
      approved: boolean
      actor: string
      note: string
      plan: string[]
    })
  | (Base & { type: 'intervention'; actions: Action[]; cost: number; forecast: Forecast })
  | (Base & { type: 'run_finished'; metrics: Metrics })

export interface ClosedEvent {
  type: 'closed'
  status: string
  error: string | null
  digest: string | null
}

export interface Meta {
  version: string
  demo: boolean
  reasoner: { spec: string; label: string; is_llm: boolean }
  langsmith: boolean
  max_size: number
  min_size: number
  environments: {
    key: string
    title: string
    summary: string
    failed_term: string
    action_names: Record<string, string>
  }[]
  strategies: { key: string; title: string; family: string; summary: string }[]
  actions: { type: ActionType; base_cost: number; description: string }[]
}

export interface RunRow {
  id: string
  created_at: string
  status: string
  config: MissionConfig
  metrics: Metrics | null
  digest: string | null
}

export interface PolicyRule {
  id: string
  description: string
  scope: string
  effect: Finding['effect']
  when: string
}

export interface IngestResult {
  graph: SystemGraph
  report: {
    nodes_read: number
    nodes_loaded: number
    edges_read: number
    edges_loaded: number
    rejected: { table: string; row: number; reason: string }[]
    defaults_filled: Record<string, number>
    ignored_columns: string[]
  }
}

export interface StudyRow {
  missions: number
  loss: number
  loss_ci95: [number, number]
  loss_cvar90: number
  loss_sd: number
  harm_rate: number
  failed_share: number
  risk_reduction: number
  availability: number
  spent: number
  violations_per_mission: number
  decision_latency_ms: number
  rollouts: number
  input_tokens: number
  output_tokens: number
  cost_usd: number
}

export interface Study {
  manifest: {
    design: {
      name: string
      question: string
      environments: string[]
      uncertainty: number[]
      seeds: number
      first_seed: number
      strategies: string[]
      treatment: string
    }
    reasoner: { spec: string; label: string; is_llm: boolean }
    missions: number
    duration_s: number
    workers: number
    finished_at: string
    code_sha256: string
    runs_sha256: string
    versions: Record<string, string>
    platform: string
  }
  summary: {
    overall: Record<string, StudyRow>
    by_environment: Record<string, Record<string, StudyRow>>
    by_uncertainty: Record<string, Record<string, StudyRow>>
    comparisons: {
      against: string
      difference: number
      ci95: [number, number]
      share_better: number
      share_tied: number
      units: number
      p_holm: number
    }[]
  }
}

export interface AuditRequest {
  environment: string
  size: number
  seed: number
  steps: number
  constraints: Constraints
  graph: SystemGraph | null
}

export interface AuditReport {
  findings: { severity: 'high' | 'medium' | 'info'; text: string; nodes: string[] }[]
  nodes: { node: string; exposure: number; spread: number; service_lost: number; stderr: number }[]
  /** Probability that an attack starting on the row's node reaches the column's node. */
  reach: number[][]
  defences: { action: Action; cost: number; service_saved: number; stderr: number }[]
  policy: {
    plans_tested: number
    denied: number
    asks_person: number
    unattended: number
  }
  assumptions: string
  steps: number
  rollouts: number
}
