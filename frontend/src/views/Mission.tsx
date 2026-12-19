import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { ActivityFeed } from '../components/ActivityFeed'
import { Controls } from '../components/Controls'
import { DecisionPanel } from '../components/DecisionPanel'
import { Legend, LineChart, type Series } from '../components/LineChart'
import { GraphLegend, NetworkGraph, nodeStatus, type Lens } from '../components/NetworkGraph'
import { Transport } from '../components/Transport'
import { usePlayback, useRun } from '../hooks/useRun'
import { compact, duration, percent } from '../lib/format'
import { decisionAt, effectsAt, spentAt, type RunModel } from '../lib/model'
import type { Meta, MissionConfig, PolicyRule, RunRow } from '../types'

interface Props {
  meta: Meta
  config: MissionConfig
  onConfig: (config: MissionConfig) => void
  visible: boolean
}

type Tab = 'decision' | 'activity' | 'policy'

export function MissionView({ meta, config, onConfig, visible }: Props) {
  const run = useRun()
  const { model } = run
  const [lens, setLens] = useState<Lens>('truth')
  const [tab, setTab] = useState<Tab>('decision')
  const [selected, setSelected] = useState<string | null>(null)
  const total = model?.config.steps ?? 0
  const available = Math.max(0, (model?.steps.length ?? 1) - 1)
  const playback = usePlayback(
    run.id,
    visible ? available : 0,
    total,
    model?.decisions.map((d) => d.step) ?? [],
  )
  const step = Math.min(playback.step, available)
  const decision = model ? decisionAt(model, step) : undefined
  const waiting = Boolean(decision?.approvalAsked && !decision.approval)

  const { start } = run
  const launch = useCallback(() => {
    setSelected(null)
    void start(config)
  }, [start, config])

  const started = useRef(false)
  useEffect(() => {
    if (started.current) return
    started.current = true
    launch()
  }, [launch])
  useEffect(() => {
    if (waiting) setTab('decision')
  }, [waiting])

  const strategy = meta.strategies.find((s) => s.key === model?.config.strategy)
  return (
    <main className="mission">
      <aside className="panel rail">
        <Controls meta={meta} config={config} onChange={onConfig}>
          <fieldset>
            <legend>Decision strategy</legend>
            <select
              aria-label="Decision strategy"
              value={config.strategy}
              onChange={(e) => onConfig({ ...config, strategy: e.target.value })}
            >
              {meta.strategies.map((s) => (
                <option key={s.key} value={s.key}>
                  {s.title}
                </option>
              ))}
            </select>
            <p className="note">
              {meta.strategies.find((s) => s.key === config.strategy)?.summary}
            </p>
            <label className="check">
              <input
                type="checkbox"
                checked={!config.auto_approve}
                onChange={(e) => onConfig({ ...config, auto_approve: !e.target.checked })}
              />
              Ask me before critical actions
            </label>
          </fieldset>
        </Controls>
        <div className="launch">
          <button className="primary" onClick={launch}>
            Run mission
          </button>
        </div>
      </aside>

      <div className="stage">
        {run.error && (
          <p className="error banner" role="alert">
            {run.error}
          </p>
        )}
        {model ? (
          <>
            <Kpis model={model} step={step} />
            <section className="panel graph-panel">
              <header>
                <div>
                  <h2>{model.graph.name}</h2>
                  <p className="note">
                    {strategy?.title}, {model.graph.nodes.length} nodes, {model.graph.edges.length}{' '}
                    links, {Math.round(model.config.uncertainty * 100)}% uncertainty
                  </p>
                </div>
                <div className="segmented" role="group" aria-label="Point of view">
                  <button aria-pressed={lens === 'truth'} onClick={() => setLens('truth')}>
                    Ground truth
                  </button>
                  <button aria-pressed={lens === 'operator'} onClick={() => setLens('operator')}>
                    What agents believe
                  </button>
                </div>
              </header>
              <NetworkGraph
                model={model}
                step={step}
                lens={lens}
                selected={selected}
                onSelect={setSelected}
                label={`System at step ${step}`}
              />
              <GraphLegend lens={lens} failedTerm={model.failedTerm} />
              {selected && (
                <NodeCard model={model} step={step} id={selected} onClose={() => setSelected(null)} />
              )}
              <Incidents model={model} step={step} />
            </section>
            <TimelinePanel model={model} step={step} playback={playback} waiting={waiting} />
          </>
        ) : (
          !run.error && <p className="empty loading">Starting the mission</p>
        )}
      </div>

      <aside className="panel rail right">
        <div className="tabs" role="tablist">
          {(['decision', 'activity', 'policy'] as const).map((t) => (
            <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
              {{ decision: 'Decision', activity: 'Agent activity', policy: 'Policy' }[t]}
              {t === 'decision' && waiting && <i className="alert-dot" aria-label="Needs you" />}
            </button>
          ))}
        </div>
        {model && decision && tab !== 'policy' && (
          <DecisionPager model={model} epoch={decision.epoch} seek={playback.seek} />
        )}
        <div className="rail-body" role="tabpanel">
          {model && decision && tab === 'decision' && (
            <DecisionPanel
              key={`${run.id}-${decision.epoch}`}
              runId={run.id}
              model={model}
              decision={decision}
              meta={meta}
            />
          )}
          {model && decision && tab === 'activity' && (
            <ActivityFeed decision={decision} family={strategy?.family ?? ''} />
          )}
          {model && tab === 'policy' && <PolicyList domain={model.graph.domain} />}
        </div>
        <RunFooter runId={run.id} model={model} meta={meta} open={run.open} />
      </aside>
    </main>
  )
}

function Kpis({ model, step }: { model: RunModel; step: number }) {
  const frame = model.steps[step]
  if (!frame) return null
  const failed = frame.failed.filter(Boolean).length
  const budget = model.config.constraints.total_budget
  const left = budget - spentAt(model, step)
  const term = model.failedTerm
  const tiles = [
    { label: 'Service availability', value: percent(frame.availability, 1) },
    {
      label: `Criticality ${term}`,
      value: percent(frame.failed_share, 1),
      detail: `agents believe ${percent(frame.believed_failed_share)}`,
    },
    { label: `Nodes ${term}`, value: String(failed), detail: `of ${frame.failed.length}` },
    { label: 'Budget left', value: left.toFixed(1), detail: `of ${budget}` },
  ]
  return (
    <dl className="kpis">
      {tiles.map((t) => (
        <div key={t.label} className="panel">
          <dt>{t.label}</dt>
          <dd>
            {t.value} {t.detail && <small>{t.detail}</small>}
          </dd>
        </div>
      ))}
    </dl>
  )
}

function TimelinePanel({
  model,
  step,
  playback,
  waiting,
}: {
  model: RunModel
  step: number
  playback: ReturnType<typeof usePlayback>
  waiting: boolean
}) {
  const x = Array.from({ length: model.config.steps + 1 }, (_, i) => i)
  const upTo = (pick: (i: number) => number | undefined) =>
    x.map((i) => (i <= step ? (pick(i) ?? null) : null))
  const forecast = model.decisions.findLast((d) => d.step <= step && d.intervention)?.intervention
    ?.forecast
  // The forecast describes the steps after the decision, so it starts one step later.
  const origin = (forecast?.from_step ?? 0) + 1
  const series: Series[] = [
    {
      key: 'availability',
      name: 'Availability',
      color: '#338ced',
      values: upTo((i) => model.steps[i]?.availability),
    },
    {
      key: 'failed',
      name: `Criticality ${model.failedTerm}`,
      color: '#e76624',
      values: upTo((i) => model.steps[i]?.failed_share),
      area: true,
    },
  ]
  if (forecast) {
    series.push({
      key: 'forecast',
      name: 'Forecast availability',
      color: '#8fbdf0',
      values: x.map((i) => (i > step ? (forecast.availability_mean[i - origin] ?? null) : null)),
      predicted: true,
    })
  }
  const offset = Math.max(0, step + 1 - origin)
  return (
    <section className="panel timeline">
      <header>
        <h2>Incident timeline</h2>
        <Legend items={series} />
      </header>
      <LineChart
        label="Availability and failed criticality over time"
        series={series}
        x={x}
        xLabel="Step"
        formatY={(v) => percent(v)}
        height={176}
        playhead={step}
        onSeek={playback.seek}
        band={
          forecast && {
            from: origin + offset,
            low: forecast.availability_p10.slice(offset),
            high: forecast.availability_p90.slice(offset),
          }
        }
        markers={[
          ...model.decisions
            .filter((d) => d.step <= step)
            .map((d) => ({
              x: d.step,
              kind: 'decision' as const,
              label: `Decision ${d.epoch + 1}: ${d.intervention?.actions.length ?? 0} actions`,
            })),
          ...model.shocks
            .filter((s) => s.step <= step)
            .map((s) => ({ x: s.step, kind: 'shock' as const, label: s.label })),
        ]}
      />
      <Transport playback={playback} step={step} total={model.config.steps} waiting={waiting} />
    </section>
  )
}

function Incidents({ model, step }: { model: RunModel; step: number }) {
  const recent = model.shocks.filter((s) => s.step <= step && step - s.step < 4).at(-1)
  if (!recent) return null
  const targets = recent.targets.map(
    (t) => model.graph.nodes[model.index.get(t) ?? -1]?.name ?? t,
  )
  return (
    <p className="incident" key={recent.seq}>
      <b aria-hidden="true">◆</b> {recent.label}
      {targets.length > 0 && `: ${targets.join(', ')}`}
    </p>
  )
}

function NodeCard({
  model,
  step,
  id,
  onClose,
}: {
  model: RunModel
  step: number
  id: string
  onClose: () => void
}) {
  const i = model.index.get(id) ?? -1
  const node = model.graph.nodes[i]
  const frame = model.steps[step]
  if (!node || !frame) return null
  const status = nodeStatus(frame.failed[i] === 1, frame.service[i] ?? 1)
  const effects = [...(effectsAt(model, step).get(id) ?? [])]
  const reading = { 1: model.failedTerm, 0: 'healthy', [-1]: 'no data' }[frame.reading[i] ?? -1]
  const count = (pick: 'source' | 'target') =>
    model.graph.edges.filter((e) => e[pick] === id).length
  const facts: [string, string][] = [
    ['True state', status === 'failed' ? model.failedTerm : status],
    ['Sensor reading', reading ?? 'no data'],
    ['Believed ' + model.failedTerm, percent(frame.belief[i] ?? 0)],
    ['Service delivered', percent(frame.service[i] ?? 0)],
    ['Criticality', node.criticality.toFixed(2)],
    ['Links in, out', `${count('target')}, ${count('source')}`],
  ]
  if (effects.length) {
    facts.push(['Interventions', effects.map((e) => model.actionNames[e] ?? e).join(', ')])
  }
  return (
    <div className="node-card">
      <header>
        <strong>{node.name}</strong>
        <button onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>
      <dl>
        {facts.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function DecisionPager({
  model,
  epoch,
  seek,
}: {
  model: RunModel
  epoch: number
  seek: (step: number) => void
}) {
  const planned = Math.ceil(model.config.steps / model.config.epoch_len)
  return (
    <nav className="pager" aria-label="Decisions">
      {Array.from({ length: planned }, (_, i) => {
        const d = model.decisions[i]
        return (
          <button
            key={i}
            aria-current={i === epoch}
            disabled={!d}
            onClick={() => d && seek(d.step)}
          >
            Decision {i + 1}
          </button>
        )
      })}
    </nav>
  )
}

const EFFECT = { deny: 'Blocks', require_approval: 'Asks a person', warn: 'Warns' }

function PolicyList({ domain }: { domain: string }) {
  const [rules, setRules] = useState<PolicyRule[] | null>(null)
  useEffect(() => {
    setRules(null)
    api.policies(domain).then(setRules, () => setRules([]))
  }, [domain])
  if (!rules) return <p className="empty loading">Loading rules</p>
  return (
    <ul className="rules">
      {rules.map((r) => (
        <li key={r.id}>
          <b className={r.effect}>{EFFECT[r.effect]}</b>
          <p>{r.description}</p>
          <code>{r.when}</code>
        </li>
      ))}
    </ul>
  )
}

function RunFooter({
  runId,
  model,
  meta,
  open,
}: {
  runId: string | null
  model: RunModel | null
  meta: Meta
  open: (id: string) => void
}) {
  const [history, setHistory] = useState<RunRow[]>([])
  const [replay, setReplay] = useState<{ id: string; text: string; ok?: boolean } | null>(null)
  const digest = model?.closed?.digest
  useEffect(() => {
    api.runs().then(setHistory, () => undefined)
  }, [runId, digest])

  const verify = async () => {
    if (!runId) return
    setReplay({ id: runId, text: 'Running the mission again' })
    try {
      const r = await api.replay(runId)
      setReplay({
        id: runId,
        ok: r.identical,
        text: r.identical
          ? 'Identical trace on a second execution'
          : 'The second execution differs from the first',
      })
    } catch (e) {
      setReplay({ id: runId, ok: false, text: e instanceof Error ? e.message : String(e) })
    }
  }
  const title = (key: string, list: { key: string; title: string }[]) =>
    list.find((x) => x.key === key)?.title ?? key
  return (
    <footer className="run-footer">
      {model?.metrics && (
        <p className="note">
          Mission loss <strong>{model.metrics.loss.toFixed(3)}</strong>,{' '}
          {duration(model.metrics.decision_latency_ms)} per decision,{' '}
          {compact(model.metrics.rollouts)} rollouts
          {model.metrics.usage.llm_calls > 0 && `, $${model.metrics.usage.cost_usd.toFixed(3)}`}
        </p>
      )}
      <div className="buttons">
        <button disabled={!digest} onClick={verify}>
          Verify replay
        </button>
        <select
          aria-label="Open a past run"
          value=""
          onChange={(e) => e.target.value && open(e.target.value)}
        >
          <option value="">Past runs</option>
          {history
            .filter((r) => r.status === 'finished' && r.id !== runId)
            .map((r) => (
              <option key={r.id} value={r.id}>
                {title(r.config.strategy, meta.strategies)},{' '}
                {r.config.graph?.name ?? title(r.config.environment, meta.environments)} #
                {r.config.seed}, loss {r.metrics?.loss.toFixed(3)}
              </option>
            ))}
        </select>
      </div>
      {replay && replay.id === runId && (
        <p className={`verdict ${replay.ok === false ? 'deny' : replay.ok ? 'pass' : ''}`}>
          <b aria-hidden="true">{replay.ok === undefined ? '…' : replay.ok ? '✓' : '×'}</b>
          {replay.text}
        </p>
      )}
    </footer>
  )
}
