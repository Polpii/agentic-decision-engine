import { useEffect, useState } from 'react'
import { api } from '../api'
import { LineChart } from '../components/LineChart'
import { RankChart, type Row } from '../components/RankChart'
import { compact, duration, percent, pValue, signed } from '../lib/format'
import { strategyColor } from '../lib/strategies'
import type { Meta, Study, StudyRow } from '../types'
import { Chart } from './Compare'

/** Stored studies. Every number is read from summary.json, which is computed from runs.csv. */
export function ResearchView({ meta }: { meta: Meta }) {
  const [studies, setStudies] = useState<Study[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [name, setName] = useState<string | null>(null)
  useEffect(() => {
    api.studies().then(setStudies, (e) => setError(String(e.message ?? e)))
  }, [])
  if (error) return <p className="error banner">{error}</p>
  if (!studies) return <p className="empty loading">Loading studies</p>
  const study = studies.find((s) => s.manifest.design.name === name) ?? studies[0]
  if (!study) {
    return (
      <main className="research">
        <section className="panel empty">
          <h2>No study yet</h2>
          <p>
            Run <code>adie experiment experiments/uncertainty-study.yaml</code> and reload this page.
          </p>
        </section>
      </main>
    )
  }
  return <StudyPage meta={meta} study={study} studies={studies} onSelect={setName} />
}

function StudyPage({
  meta,
  study,
  studies,
  onSelect,
}: {
  meta: Meta
  study: Study
  studies: Study[]
  onSelect: (name: string) => void
}) {
  const { manifest, summary } = study
  const { design } = manifest
  const title = (key: string) => meta.strategies.find((s) => s.key === key)?.title ?? key
  const treatment = title(design.treatment)
  const [split, setSplit] = useState<'by_uncertainty' | 'by_environment'>('by_uncertainty')

  const rows = (pick: (r: StudyRow) => number, detail?: (r: StudyRow) => string): Row[] =>
    design.strategies.map((key) => {
      const r = summary.overall[key]!
      return {
        key,
        name: title(key),
        color: strategyColor(key),
        value: pick(r),
        detail: detail?.(r),
      }
    })
  const without = (list: Row[], ...keys: string[]) => list.filter((r) => !keys.includes(r.key))
  const environmentName = (key: string) =>
    meta.environments.find((e) => e.key === key)?.title ?? key

  return (
    <main className="research">
      <section className="panel intro">
        <h2>{design.question}</h2>
        <Findings study={study} title={title} />
        {!manifest.reasoner.is_llm && (
          <p className="caveat">
            <b>No language model took part.</b> The agents reasoned with fixed offline rules, so
            agentic rows show what the orchestration and its tools contribute. They are not evidence
            about how a language model would decide.
          </p>
        )}
        <p className="note">
          {manifest.missions.toLocaleString('en-US')} missions: {design.environments.length}{' '}
          environments, {design.uncertainty.length} uncertainty levels, {design.seeds} seeds,{' '}
          {design.strategies.length} strategies. All strategies met the same worlds.
        </p>
        {studies.length > 1 && (
          <select
            aria-label="Study"
            value={design.name}
            onChange={(e) => onSelect(e.target.value)}
          >
            {studies.map((s) => (
              <option key={s.manifest.design.name}>{s.manifest.design.name}</option>
            ))}
          </select>
        )}
      </section>

      <div className="chart-grid wide">
        <Chart title="Mean mission loss" note="With 95% confidence intervals. Lower is better.">
          <RankChart
            kind="dot"
            label="Mean loss by strategy"
            format={(v) => v.toFixed(3)}
            rows={rows((r) => r.loss).map((r) => {
              const ci = summary.overall[r.key]!.loss_ci95
              return {
                ...r,
                interval: ci,
                detail: `95% interval ${ci[0].toFixed(3)} to ${ci[1].toFixed(3)}`,
              }
            })}
          />
        </Chart>
        <Chart
          title={`${treatment} against each strategy`}
          note={`Difference in loss on identical worlds. Left of zero favours ${treatment}.`}
        >
          <RankChart
            kind="dot"
            label={`Paired loss difference of ${treatment}`}
            format={(v) => signed(v)}
            reference={{ value: 0, label: 'No difference' }}
            rows={summary.comparisons.map((c) => ({
              key: c.against,
              name: title(c.against),
              color: strategyColor(c.against),
              value: c.difference,
              interval: c.ci95,
              detail: `95% interval ${signed(c.ci95[0])} to ${signed(c.ci95[1])}, adjusted p ${pValue(c.p_holm)}, better in ${percent(c.share_better)} of ${c.units} world groups`,
            }))}
          />
        </Chart>
      </div>

      <section className="panel">
        <header>
          <div>
            <h2>Where the differences come from</h2>
            <p className="note">Mean loss by condition.</p>
          </div>
          <div className="segmented" role="group" aria-label="Split by">
            <button
              aria-pressed={split === 'by_uncertainty'}
              onClick={() => setSplit('by_uncertainty')}
            >
              Uncertainty
            </button>
            <button
              aria-pressed={split === 'by_environment'}
              onClick={() => setSplit('by_environment')}
            >
              Environment
            </button>
          </div>
        </header>
        {split === 'by_uncertainty' ? (
          <UncertaintyMultiples study={study} title={title} />
        ) : (
          <div className="chart-grid three">
            {design.environments.map((e) => (
              <div key={e}>
                <h3>{environmentName(e)}</h3>
                <RankChart
                  kind="dot"
                  label={`Mean loss in ${environmentName(e)}`}
                  format={(v) => v.toFixed(3)}
                  nameWidth={142}
                  rows={design.strategies.map((s) => {
                    const r = summary.by_environment[e]![s]!
                    return {
                      key: s,
                      name: title(s),
                      color: strategyColor(s),
                      value: r.loss,
                      interval: r.loss_ci95,
                      detail: `95% interval ${r.loss_ci95[0].toFixed(3)} to ${r.loss_ci95[1].toFixed(3)}`,
                    }
                  })}
                />
              </div>
            ))}
          </div>
        )}
      </section>

      <div className="chart-grid three">
        <Chart title="Risk reduction" note="Failed criticality avoided against no intervention.">
          <RankChart
            kind="bar"
            label="Risk reduction by strategy"
            format={(v) => percent(v)}
            rows={without(
              rows((r) => r.risk_reduction),
              'noop',
            )}
          />
        </Chart>
        <Chart title="Service availability" note="Weighted by criticality, averaged over missions.">
          <RankChart
            kind="bar"
            label="Availability by strategy"
            format={(v) => percent(v)}
            rows={rows((r) => r.availability)}
          />
        </Chart>
        <Chart
          title="Harmful missions"
          note="Share of missions that ended worse than doing nothing."
        >
          <RankChart
            kind="bar"
            label="Harm rate by strategy"
            format={(v) => percent(v)}
            rows={without(
              rows((r) => r.harm_rate),
              'noop',
            )}
          />
        </Chart>
        <Chart title="Worst cases" note="Mean loss of the worst 10% of missions (CVaR).">
          <RankChart
            kind="bar"
            label="Tail loss by strategy"
            format={(v) => v.toFixed(3)}
            rows={rows((r) => r.loss_cvar90)}
          />
        </Chart>
        <Chart
          title="Decision latency"
          note={`Per decision, measured with ${manifest.workers} workers in parallel.`}
        >
          <RankChart
            kind="bar"
            label="Latency by strategy"
            format={duration}
            rows={without(
              rows((r) => r.decision_latency_ms),
              'noop',
            )}
          />
        </Chart>
        <Chart title="Computation" note="Monte Carlo rollouts per mission.">
          <RankChart
            kind="bar"
            label="Rollouts by strategy"
            format={compact}
            rows={without(
              rows((r) => r.rollouts),
              'noop',
            )}
          />
        </Chart>
      </div>

      <section className="panel">
        <header>
          <h2>Full table</h2>
        </header>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Loss</th>
                <th>95% interval</th>
                <th>Worst 10%</th>
                <th>Harmful</th>
                <th>Risk reduction</th>
                <th>Availability</th>
                <th>Spent</th>
                <th>Violations</th>
                <th>Latency</th>
                <th>Rollouts</th>
                <th>LLM cost</th>
              </tr>
            </thead>
            <tbody>
              {design.strategies.map((s) => {
                const r = summary.overall[s]!
                return (
                  <tr key={s}>
                    <th>{title(s)}</th>
                    <td>{r.loss.toFixed(4)}</td>
                    <td>
                      {r.loss_ci95[0].toFixed(4)} to {r.loss_ci95[1].toFixed(4)}
                    </td>
                    <td>{r.loss_cvar90.toFixed(4)}</td>
                    <td>{percent(r.harm_rate, 1)}</td>
                    <td>{percent(r.risk_reduction, 1)}</td>
                    <td>{percent(r.availability, 1)}</td>
                    <td>{r.spent.toFixed(1)}</td>
                    <td>{r.violations_per_mission.toFixed(2)}</td>
                    <td>{duration(r.decision_latency_ms)}</td>
                    <td>{compact(r.rollouts)}</td>
                    <td>{r.input_tokens > 0 ? `$${r.cost_usd.toFixed(3)}` : 'none used'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel provenance">
        <header>
          <h2>Provenance</h2>
        </header>
        <dl>
          <Fact name="Reasoner">{manifest.reasoner.label}</Fact>
          <Fact name="Finished">{new Date(manifest.finished_at).toLocaleString('en-GB')}</Fact>
          <Fact name="Duration">{duration(manifest.duration_s * 1000)}</Fact>
          <Fact name="Seeds">
            {design.first_seed} to {design.first_seed + design.seeds - 1}
          </Fact>
          <Fact name="Code SHA-256">
            <code>{manifest.code_sha256.slice(0, 16)}</code>
          </Fact>
          <Fact name="Data SHA-256">
            <code>{manifest.runs_sha256.slice(0, 16)}</code>
          </Fact>
          <Fact name="Versions">
            {Object.entries(manifest.versions)
              .map(([k, v]) => `${k} ${v}`)
              .join(', ')}
          </Fact>
          <Fact name="Raw data">
            <code>results/{design.name}/runs.csv</code>
          </Fact>
        </dl>
      </section>
    </main>
  )
}

function Fact({ name, children }: { name: string; children: React.ReactNode }) {
  return (
    <div>
      <dt>{name}</dt>
      <dd>{children}</dd>
    </div>
  )
}

/**
 * States what the study supports, and nothing beyond. A difference counts only when the adjusted
 * test and the confidence interval agree.
 */
function Findings({ study, title }: { study: Study; title: (key: string) => string }) {
  const { comparisons } = study.summary
  const name = title(study.manifest.design.treatment)
  const deployable = comparisons.filter((c) => c.against !== 'clairvoyant')
  const agrees = (c: (typeof comparisons)[number]) =>
    c.p_holm < 0.05 && Math.sign(c.ci95[0]) === Math.sign(c.ci95[1])
  const conclusive = deployable.filter(agrees)
  const list = (keys: string[]) =>
    new Intl.ListFormat('en-GB').format(keys.map((k) => inSentence(title(k))))
  const better = conclusive.filter((c) => c.difference < 0).map((c) => c.against)
  const worse = conclusive.filter((c) => c.difference > 0).map((c) => c.against)
  const open = deployable.filter((c) => !agrees(c)).map((c) => c.against)
  return (
    <ul className="answer">
      {better.length > 0 && (
        <li>
          {name} had a lower loss than {list(better)}.
        </li>
      )}
      {worse.length > 0 && (
        <li>
          {name} had a higher loss than {list(worse)}.
        </li>
      )}
      {open.length > 0 && (
        <li>
          No reliable difference was found between {inSentence(name)} and {list(open)}.
        </li>
      )}
    </ul>
  )
}

/** Lowers the first letter only, which keeps names such as Monte Carlo intact. */
const inSentence = (s: string) => s.charAt(0).toLowerCase() + s.slice(1)

/** One small chart per strategy, with the other strategies in grey for context. */
function UncertaintyMultiples({ study, title }: { study: Study; title: (key: string) => string }) {
  const { design } = study.manifest
  const x = design.uncertainty
  const loss = (s: string) => x.map((u) => study.summary.by_uncertainty[pythonKey(u)]![s]!.loss)
  const all = design.strategies.flatMap(loss)
  const min = Math.floor(Math.min(...all) * 20) / 20
  const max = Math.ceil(Math.max(...all) * 20) / 20
  return (
    <div className="multiples">
      {design.strategies.map((s) => (
        <div key={s}>
          <h3>{title(s)}</h3>
          <LineChart
            label={`Loss of ${title(s)} by uncertainty`}
            x={x}
            xTicks={x}
            xLabel="Uncertainty"
            formatX={(v) => percent(v)}
            formatY={(v) => v.toFixed(2)}
            min={min}
            max={max}
            height={150}
            series={[
              ...(s === 'noop' || !design.strategies.includes('noop')
                ? []
                : [{ key: 'noop', name: title('noop'), color: '#4d5666', values: loss('noop') }]),
              { key: s, name: title(s), color: strategyColor(s), values: loss(s) },
            ]}
          />
        </div>
      ))}
    </div>
  )
}

/** Python writes whole floats as "1.0", JavaScript as "1". */
const pythonKey = (u: number) => (Number.isInteger(u) ? u.toFixed(1) : String(u))
