import { useCallback, useEffect, useRef, useState } from 'react'
import { Controls } from '../components/Controls'
import { LineChart } from '../components/LineChart'
import { GraphLegend, NetworkGraph } from '../components/NetworkGraph'
import { RankChart, type Row } from '../components/RankChart'
import { Transport } from '../components/Transport'
import { usePlayback, useRun, type Run } from '../hooks/useRun'
import { compact, duration, percent } from '../lib/format'
import { strategyColor } from '../lib/strategies'
import type { Meta, Metrics, MissionConfig } from '../types'

const MAX = 4

interface Props {
  meta: Meta
  config: MissionConfig
  onConfig: (config: MissionConfig) => void
  visible: boolean
}

/** Runs several strategies on the same world, with the same luck, side by side. */
export function CompareView({ meta, config, onConfig, visible }: Props) {
  const [chosen, setChosen] = useState(['noop', 'greedy_mc', 'single_agent', 'hybrid'])
  const [active, setActive] = useState<string[]>([])
  const [launch, setLaunch] = useState(0)
  // Hooks cannot be called in a loop of varying length, so there is one per slot.
  const slots = [useRun(), useRun(), useRun(), useRun()]
  const runs = active.map((key, i) => ({ key, run: slots[i] as Run }))
  const total = runs[0]?.run.model?.config.steps ?? config.steps
  const available = runs.length
    ? Math.min(...runs.map(({ run }) => Math.max(0, (run.model?.steps.length ?? 1) - 1)))
    : 0
  const playback = usePlayback(String(launch), visible ? available : 0, total, [])
  const step = Math.min(playback.step, available)
  const title = (key: string) => meta.strategies.find((s) => s.key === key)?.title ?? key

  const compare = useCallback(() => {
    const ordered = meta.strategies.map((s) => s.key).filter((k) => chosen.includes(k))
    setActive(ordered)
    setLaunch((n) => n + 1)
    ordered.forEach((strategy, i) => {
      void slots[i]?.start({ ...config, strategy, auto_approve: true })
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- slots are stable callbacks
  }, [chosen, config, meta.strategies])

  const started = useRef(false)
  useEffect(() => {
    if (!visible || started.current) return
    started.current = true
    compare()
  }, [visible, compare])

  const toggle = (key: string) =>
    setChosen((c) =>
      c.includes(key) ? c.filter((k) => k !== key) : c.length < MAX ? [...c, key] : c,
    )
  const errors = [...new Set(runs.flatMap(({ run }) => (run.error ? [run.error] : [])))]
  const done = runs.filter(({ run }) => run.model?.metrics)
  const failedTerm = runs[0]?.run.model?.failedTerm ?? 'failed'

  const rows = (pick: (m: Metrics) => number): Row[] =>
    done.map(({ key, run }) => ({
      key,
      name: title(key),
      color: strategyColor(key),
      value: pick(run.model!.metrics!),
    }))
  const waiting = done.find(({ key }) => key === 'noop')?.run.model?.metrics?.failed_share

  return (
    <main className="compare">
      <aside className="panel rail">
        <Controls meta={meta} config={config} onChange={onConfig}>
          <fieldset>
            <legend>Strategies, up to {MAX}</legend>
            {meta.strategies.map((s) => (
              <label className="check" key={s.key} title={s.summary}>
                <input
                  type="checkbox"
                  checked={chosen.includes(s.key)}
                  disabled={!chosen.includes(s.key) && chosen.length >= MAX}
                  onChange={() => toggle(s.key)}
                />
                <i className="swatch" style={{ background: strategyColor(s.key) }} />
                {s.title}
              </label>
            ))}
          </fieldset>
        </Controls>
        <div className="launch">
          <button className="primary" disabled={chosen.length < 2} onClick={compare}>
            Compare strategies
          </button>
        </div>
      </aside>

      <div className="stage">
        {errors.map((e) => (
          <p className="error banner" role="alert" key={e}>
            {e}
          </p>
        ))}
        <section className="panel">
          <header>
            <div>
              <h2>Same world, different decisions</h2>
              <p className="note">
                Every strategy meets the same failures, sensors and shocks. One world is an
                illustration, not evidence. Averages over many worlds are under Research.
              </p>
            </div>
          </header>
          <div className="arena" style={{ '--columns': Math.max(2, runs.length) } as never}>
            {runs.map(({ key, run }) => {
              const frame = run.model?.steps[step]
              return (
                <article key={key}>
                  <h3>
                    <i className="swatch" style={{ background: strategyColor(key) }} />
                    {title(key)}
                  </h3>
                  {run.model ? (
                    <NetworkGraph
                      model={run.model}
                      step={step}
                      lens="truth"
                      compact
                      label={`${title(key)} at step ${step}`}
                    />
                  ) : (
                    <div className="graph empty loading">Computing</div>
                  )}
                  <dl>
                    <div>
                      <dt>Availability</dt>
                      <dd>{frame ? percent(frame.availability) : '–'}</dd>
                    </div>
                    <div>
                      <dt>Criticality {failedTerm}</dt>
                      <dd>{frame ? percent(frame.failed_share) : '–'}</dd>
                    </div>
                  </dl>
                </article>
              )
            })}
          </div>
          <GraphLegend lens="truth" failedTerm={failedTerm} />
          <Transport playback={playback} step={step} total={total} />
        </section>

        <section className="panel">
          <header>
            <h2>Service availability over time</h2>
          </header>
          <LineChart
            label="Availability by strategy over time"
            series={runs.map(({ key, run }) => ({
              key,
              name: title(key),
              color: strategyColor(key),
              values: Array.from({ length: total + 1 }, (_, i) =>
                i <= step ? (run.model?.steps[i]?.availability ?? null) : null,
              ),
            }))}
            x={Array.from({ length: total + 1 }, (_, i) => i)}
            xLabel="Step"
            formatY={(v) => percent(v)}
            height={230}
            playhead={step}
            onSeek={playback.seek}
            endLabels
          />
        </section>

        {done.length === runs.length && done.length > 0 && (
          <>
            <div className="chart-grid">
              <Chart title="Mission loss" note="Risk, lost service and spending. Lower is better.">
                <RankChart
                  kind="bar"
                  label="Mission loss by strategy"
                  rows={rows((m) => m.loss)}
                  format={(v) => v.toFixed(3)}
                />
              </Chart>
              {waiting !== undefined && waiting > 0 && (
                <Chart
                  title="Risk reduction"
                  note="Failed criticality avoided, compared with no intervention."
                >
                  <RankChart
                    kind="bar"
                    label="Risk reduction by strategy"
                    rows={rows((m) => 1 - m.failed_share / waiting).filter((r) => r.key !== 'noop')}
                    format={(v) => percent(v)}
                  />
                </Chart>
              )}
              <Chart title="Decision latency" note="Measured time per decision.">
                <RankChart
                  kind="bar"
                  label="Decision latency by strategy"
                  rows={rows((m) => m.decision_latency_ms)}
                  format={duration}
                />
              </Chart>
              <Chart title="Computation" note="Monte Carlo rollouts over the mission.">
                <RankChart
                  kind="bar"
                  label="Rollouts by strategy"
                  rows={rows((m) => m.rollouts)}
                  format={compact}
                />
              </Chart>
            </div>
            <section className="panel">
              <header>
                <h2>All measurements</h2>
              </header>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Strategy</th>
                      <th>Loss</th>
                      <th>Availability</th>
                      <th>Peak failed</th>
                      <th>Spent</th>
                      <th>Actions</th>
                      <th>Violations proposed</th>
                      <th>Approvals</th>
                      <th>Latency</th>
                      <th>Rollouts</th>
                      <th>LLM cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {done.map(({ key, run }) => {
                      const m = run.model!.metrics!
                      return (
                        <tr key={key}>
                          <th>{title(key)}</th>
                          <td>{m.loss.toFixed(3)}</td>
                          <td>{percent(m.availability, 1)}</td>
                          <td>{percent(m.peak_failed_share, 1)}</td>
                          <td>{m.spent.toFixed(1)}</td>
                          <td>{m.actions}</td>
                          <td>{m.violations_proposed}</td>
                          <td>{m.approvals_requested}</td>
                          <td>{duration(m.decision_latency_ms)}</td>
                          <td>{compact(m.rollouts)}</td>
                          <td>
                            {m.usage.llm_calls > 0 ? `$${m.usage.cost_usd.toFixed(3)}` : 'none used'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </div>
    </main>
  )
}

export function Chart({
  title,
  note,
  children,
}: {
  title: string
  note: string
  children: React.ReactNode
}) {
  return (
    <section className="panel">
      <header>
        <div>
          <h2>{title}</h2>
          <p className="note">{note}</p>
        </div>
      </header>
      {children}
    </section>
  )
}
