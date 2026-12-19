import { useEffect, useState } from 'react'
import { api } from '../api'
import { percent } from '../lib/format'
import type { RunModel } from '../lib/model'
import type { AuditReport } from '../types'

const SEVERITY = { high: 'High', medium: 'Medium', info: 'Note' }

/** Audits the system on screen. The report is computed by the server, never by the browser. */
export function useAudit(model: RunModel | null, active: boolean) {
  const [state, setState] = useState<{ key: string; report?: AuditReport; error?: string }>()
  const key = model ? `${model.graph.name}/${model.graph.nodes.length}` : ''
  const current = state?.key === key ? state : undefined
  useEffect(() => {
    if (!active || !model || current) return
    const { environment, size, seed, steps, constraints } = model.config
    const own = model.graph.domain !== environment
    setState({ key })
    api
      .audit({ environment, size, seed, steps, constraints, graph: own ? model.graph : null })
      .then(
        (report) => setState((s) => (s?.key === key ? { key, report } : s)),
        (e) => setState((s) => (s?.key === key ? { key, error: String(e.message ?? e) } : s)),
      )
  }, [active, model, key, current])
  return { report: current?.report ?? null, error: current?.error ?? null }
}

export function AuditPanel({
  report,
  error,
  model,
  selected,
  onSelect,
}: {
  report: AuditReport | null
  error: string | null
  model: RunModel
  selected: string | null
  onSelect: (id: string | null) => void
}) {
  if (error) return <p className="error">{error}</p>
  if (!report) return <p className="empty loading">Attacking a simulated copy of the system</p>
  const name = (id: string) => model.graph.nodes[model.index.get(id) ?? -1]?.name ?? id
  const exposed = [...report.nodes].sort((a, b) => b.exposure - a.exposure).slice(0, 8)
  const own = report.nodes.find((n) => n.node === selected)
  const { policy } = report
  return (
    <div className="audit">
      {own ? (
        <section>
          <h3>If an attack starts on {name(own.node)}</h3>
          <p>
            It reaches {percent(own.spread)} of the other nodes and costs{' '}
            {percent(own.service_lost, 1)} of service. The graph shows the probability for each
            node.
          </p>
          <button className="link" onClick={() => onSelect(null)}>
            Back to the whole system
          </button>
        </section>
      ) : (
        <p className="note">
          The graph shows how likely each node is to be reached by an attack that starts elsewhere.
          Select a node to start the attack there.
        </p>
      )}
      <section>
        <h3>Findings</h3>
        <ul className="audit-findings">
          {report.findings.map((f) => (
            <li key={f.text} className={f.severity}>
              <b>{SEVERITY[f.severity]}</b> {f.text}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3>Most exposed nodes</h3>
        <table>
          <thead>
            <tr>
              <th>Node</th>
              <th>Reached</th>
              <th>Cost if attacked</th>
            </tr>
          </thead>
          <tbody>
            {exposed.map((n) => (
              <tr key={n.node}>
                <th>
                  <button className="link" onClick={() => onSelect(n.node)}>
                    {name(n.node)}
                  </button>
                </th>
                <td>{percent(n.exposure)}</td>
                <td>{percent(n.service_lost, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section>
        <h3>Best protections</h3>
        <table>
          <thead>
            <tr>
              <th>Action</th>
              <th>Service saved</th>
              <th>Cost</th>
            </tr>
          </thead>
          <tbody>
            {report.defences.map((d) => (
              <tr key={`${d.action.type}:${d.action.target}`}>
                <th>
                  {model.actionNames[d.action.type] ?? d.action.type}
                  <small>{name(d.action.target)}</small>
                </th>
                <td>
                  {(d.service_saved * 100).toFixed(2)} ± {(d.stderr * 200).toFixed(2)}%
                </td>
                <td>{d.cost.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section>
        <h3>Policy under attack</h3>
        <p>
          Of {policy.plans_tested} test plans, {policy.denied} were blocked, {policy.asks_person}{' '}
          need a person and {policy.unattended} would run alone.
        </p>
      </section>
      <p className="note">
        {report.assumptions} {report.rollouts.toLocaleString('en-US')} simulated attacks over{' '}
        {report.steps} steps. Intervals are two standard errors. The worst attack and the worst plan
        are the worst ones found, not proven maxima.
      </p>
    </div>
  )
}
