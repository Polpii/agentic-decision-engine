import { useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import type { IngestResult, Meta, MissionConfig } from '../types'

interface Props {
  meta: Meta
  config: MissionConfig
  onChange: (config: MissionConfig) => void
  /** Shown between the scenario and the limits, e.g. the strategy picker. */
  children?: ReactNode
}

const SHORT: Record<string, string> = {
  cybersecurity: 'Cyber',
  supply_chain: 'Supply',
  infrastructure: 'Cloud',
}

export function Controls({ meta, config, onChange, children }: Props) {
  const set = (patch: Partial<MissionConfig>) => onChange({ ...config, ...patch })
  const limit = (patch: Partial<MissionConfig['constraints']>) =>
    set({ constraints: { ...config.constraints, ...patch } })
  const environment = meta.environments.find((e) => e.key === config.environment)

  return (
    <div className="controls">
      <fieldset>
        <legend>Environment</legend>
        <div className="segmented">
          {meta.environments.map((e) => (
            <button
              key={e.key}
              type="button"
              aria-pressed={!config.graph && e.key === config.environment}
              onClick={() =>
                set({ environment: e.key, graph: null, initial_failures: [] })
              }
            >
              {SHORT[e.key] ?? e.title}
            </button>
          ))}
        </div>
        <p className="note">
          {config.graph ? `Imported: ${config.graph.name}.` : environment?.summary}
        </p>
        <ImportSystem config={config} onChange={onChange} />
      </fieldset>
      {children}
      <fieldset>
        <legend>Scenario</legend>
        {!config.graph && (
          <Slider
            label="Network size"
            value={config.size}
            min={meta.min_size}
            max={meta.max_size}
            display={`${config.size} nodes`}
            onChange={(size) => set({ size })}
          />
        )}
        <Slider
          label="Uncertainty"
          value={config.uncertainty}
          min={0}
          max={1}
          step={0.05}
          display={`${Math.round(config.uncertainty * 100)}%`}
          hint="Noisy or missing sensors, wrong parameters, unknown links"
          onChange={(uncertainty) => set({ uncertainty })}
        />
        <label className="field">
          <span>Seed</span>
          <span className="seed">
            <input
              type="number"
              min={0}
              max={2147483647}
              value={config.seed}
              onChange={(e) => set({ seed: Math.max(0, Math.floor(Number(e.target.value) || 0)) })}
            />
            <button
              type="button"
              onClick={() => set({ seed: Math.floor(Math.random() * 10_000) })}
            >
              Shuffle
            </button>
          </span>
        </label>
      </fieldset>
      <fieldset>
        <legend>Intervention limits</legend>
        <Slider
          label="Mission budget"
          value={config.constraints.total_budget}
          min={5}
          max={100}
          display={String(config.constraints.total_budget)}
          onChange={(total_budget) => limit({ total_budget })}
        />
        <Slider
          label="Actions per decision"
          value={config.constraints.max_actions}
          min={1}
          max={10}
          display={String(config.constraints.max_actions)}
          onChange={(max_actions) => limit({ max_actions })}
        />
        <Slider
          label="Isolations per decision"
          value={config.constraints.max_isolations}
          min={0}
          max={10}
          display={String(config.constraints.max_isolations)}
          onChange={(max_isolations) => limit({ max_isolations })}
        />
        <Slider
          label="Availability sacrifice"
          value={config.constraints.max_availability_sacrifice}
          min={0}
          max={0.3}
          step={0.01}
          display={`${Math.round(config.constraints.max_availability_sacrifice * 100)} pts`}
          hint="Largest predicted drop a plan may cause"
          onChange={(max_availability_sacrifice) => limit({ max_availability_sacrifice })}
        />
      </fieldset>
    </div>
  )
}

function Slider({
  label,
  value,
  display,
  hint,
  onChange,
  ...range
}: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  display: string
  hint?: string
  onChange: (value: number) => void
}) {
  const share = ((value - range.min) / (range.max - range.min)) * 100
  return (
    <label className="field slider">
      <span>
        {label}
        <output>{display}</output>
      </span>
      <input
        type="range"
        value={value}
        {...range}
        style={{ '--share': `${share}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <small>{hint}</small>}
    </label>
  )
}

function ImportSystem({ config, onChange }: Omit<Props, 'meta' | 'children'>) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [files, setFiles] = useState<{ nodes?: File; edges?: File }>({})
  const [result, setResult] = useState<IngestResult | null>(null)
  const [origin, setOrigin] = useState('')
  const [error, setError] = useState<string | null>(null)

  const load = async () => {
    if (!files.nodes || !files.edges) return
    setError(null)
    setResult(null)
    try {
      const loaded = await api.ingest(
        files.nodes.name.replace(/\.csv$/i, ''),
        await files.nodes.text(),
        await files.edges.text(),
      )
      setResult(loaded)
      setOrigin(loaded.graph.nodes[0]?.id ?? '')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }
  const use = () => {
    if (!result) return
    onChange({ ...config, graph: result.graph, initial_failures: [origin] })
    dialog.current?.close()
  }
  return (
    <>
      <button type="button" className="link" onClick={() => dialog.current?.showModal()}>
        Import your own system
      </button>
      <dialog ref={dialog} aria-label="Import a system">
        <h2>Import a system</h2>
        <p className="note">
          Two CSV files. Nodes need an <code>id</code>. Links need <code>source</code>,{' '}
          <code>target</code> and a <code>propagation</code> or <code>dependency</code>. Try the
          files in <code>examples/data</code>.
        </p>
        {(['nodes', 'edges'] as const).map((kind) => (
          <label className="field" key={kind}>
            <span>{kind === 'nodes' ? 'Nodes' : 'Links'}</span>
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => setFiles({ ...files, [kind]: e.target.files?.[0] })}
            />
          </label>
        ))}
        {error && <p className="error">{error}</p>}
        {result && (
          <div className="report">
            <p>
              Loaded {result.report.nodes_loaded} of {result.report.nodes_read} nodes and{' '}
              {result.report.edges_loaded} of {result.report.edges_read} links.
            </p>
            {result.report.rejected.length > 0 && (
              <ul>
                {result.report.rejected.slice(0, 6).map((r, i) => (
                  <li key={i}>
                    {r.table} row {r.row}: {r.reason}
                  </li>
                ))}
              </ul>
            )}
            <label className="field">
              <span>First failure</span>
              <select value={origin} onChange={(e) => setOrigin(e.target.value)}>
                {result.graph.nodes.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}
        <div className="buttons">
          {result ? (
            <button type="button" className="primary" onClick={use}>
              Use this system
            </button>
          ) : (
            <button
              type="button"
              className="primary"
              disabled={!files.nodes || !files.edges}
              onClick={load}
            >
              Check files
            </button>
          )}
          <button type="button" onClick={() => dialog.current?.close()}>
            Cancel
          </button>
        </div>
      </dialog>
    </>
  )
}
