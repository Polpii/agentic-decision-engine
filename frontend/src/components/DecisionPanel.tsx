import { useEffect, useState } from 'react'
import { api } from '../api'
import { compact, duration, percent } from '../lib/format'
import { parseKey, type Decision, type RunModel } from '../lib/model'
import type { Action, Finding, Meta, Verdict } from '../types'
import { ActionGlyph } from './NetworkGraph'

interface Props {
  runId: string | null
  model: RunModel
  decision: Decision
  meta: Meta
}

export function DecisionPanel({ runId, model, decision, meta }: Props) {
  const { proposal, intervention, verdict, corrected, approval, approvalAsked } = decision
  const waiting = approvalAsked && !approval
  const actions =
    intervention?.actions ??
    (corrected ? corrected.plan.map(parseKey) : undefined) ??
    proposal?.actions
  const forecast = intervention?.forecast
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length)

  if (!proposal) return <p className="empty">The strategy is working on this decision.</p>
  return (
    <div className="decision">
      {waiting && runId && (
        <ApprovalForm runId={runId} reasons={approvalAsked.reasons} cost={approvalAsked.cost} />
      )}
      <section>
        <h3>{waiting ? 'Proposed plan' : 'Plan in force'}</h3>
        {actions?.length ? (
          <ul className="plan">
            {actions.map((a) => (
              <PlanItem key={`${a.type}:${a.target}`} action={a} model={model} meta={meta} />
            ))}
          </ul>
        ) : (
          <p className="empty">No intervention. Budget is kept for later.</p>
        )}
      </section>
      <section>
        <h3>Why</h3>
        <p className="rationale">{proposal.rationale}</p>
        {forecast && (
          <p className="note">
            Forecast to the end of the mission: {percent(mean(forecast.availability_mean), 1)}{' '}
            average availability with this plan, {percent(mean(forecast.waiting_mean), 1)} without
            it.
          </p>
        )}
        <p className="note">
          Decided in {duration(proposal.latency_ms)}
          {proposal.rollouts > 0 && ` after ${compact(proposal.rollouts)} simulated futures`}.
        </p>
      </section>
      {verdict && (
        <section>
          <h3>Policy verification</h3>
          <VerdictView verdict={verdict.verdict} />
          {corrected && (
            <p className="note">
              The gate removed what policy denies. {corrected.plan.length} of{' '}
              {verdict.plan.length} actions remain.
            </p>
          )}
          {approval && (
            <p className="note">
              {approval.approved ? 'Approved' : 'Rejected'} by {approval.actor}
              {approval.note && `: “${approval.note}”`}.
            </p>
          )}
        </section>
      )}
    </div>
  )
}

function PlanItem({ action, model, meta }: { action: Action; model: RunModel; meta: Meta }) {
  const node = model.graph.nodes[model.index.get(action.target) ?? -1]
  const info = meta.actions.find((a) => a.type === action.type)
  return (
    <li title={info?.description}>
      <ActionGlyph type={action.type} />
      <div>
        <strong>{model.actionNames[action.type] ?? action.type}</strong>
        <span>{node?.name ?? action.target}</span>
      </div>
    </li>
  )
}

const EFFECT: Record<Finding['effect'], string> = {
  deny: 'Denied',
  require_approval: 'Needs approval',
  warn: 'Warning',
}

export function VerdictView({ verdict }: { verdict: Verdict }) {
  return (
    <>
      <p className={`verdict ${verdict.allowed ? 'pass' : 'deny'}`}>
        <b aria-hidden="true">{verdict.allowed ? '✓' : '×'}</b>
        {verdict.allowed
          ? `Allowed by all ${verdict.rules_checked} rules`
          : 'Blocked by policy as proposed'}
      </p>
      {verdict.findings.length > 0 && (
        <ul className="findings">
          {verdict.findings.map((f, i) => (
            <li key={i} className={f.effect}>
              <b>{EFFECT[f.effect]}</b>
              {f.description}
              {f.action && <code>{parseKey(f.action).target}</code>}
            </li>
          ))}
        </ul>
      )}
    </>
  )
}

function ApprovalForm({
  runId,
  reasons,
  cost,
}: {
  runId: string
  reasons: Finding[]
  cost: number
}) {
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => setError(null), [runId])

  const answer = async (approved: boolean) => {
    setBusy(true)
    setError(null)
    try {
      await api.approve(runId, approved, note)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setBusy(false)
    }
  }
  return (
    <section className="approval" role="alert">
      <h3>Your approval is needed</h3>
      <ul>
        {[...new Set(reasons.map((r) => r.description))].map((d) => (
          <li key={d}>{d}</li>
        ))}
      </ul>
      <p className="note">
        Plan cost: {cost.toFixed(1)}. Rejecting drops only what needs approval. You answer as the
        duty approver.
      </p>
      <input
        value={note}
        maxLength={500}
        onChange={(e) => setNote(e.target.value)}
        placeholder="Note for the audit trail (optional)"
        aria-label="Note for the audit trail"
      />
      <div className="buttons">
        <button className="primary" disabled={busy} onClick={() => answer(true)}>
          Approve plan
        </button>
        <button disabled={busy} onClick={() => answer(false)}>
          Reject
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </section>
  )
}
