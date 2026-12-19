import { useEffect, useState } from 'react'
import { api, ApiError, setKeys, useDemoKeys as applyDemoKeys } from './api'
import type { Meta, MissionConfig } from './types'
import { CompareView } from './views/Compare'
import { MissionView } from './views/Mission'
import { ResearchView } from './views/Research'

const VIEWS = { mission: 'Mission', compare: 'Compare', research: 'Research' } as const
type View = keyof typeof VIEWS

const INITIAL: MissionConfig = {
  environment: 'cybersecurity',
  size: 32,
  seed: 7,
  uncertainty: 0.4,
  steps: 24,
  epoch_len: 6,
  strategy: 'hybrid',
  constraints: {
    total_budget: 40,
    max_actions: 5,
    max_isolations: 3,
    max_availability_sacrifice: 0.08,
  },
  auto_approve: false,
}

const readView = (): View => {
  const hash = location.hash.slice(1)
  return hash in VIEWS ? (hash as View) : 'mission'
}

export function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [access, setAccess] = useState<'checking' | 'needed' | 'ok'>('checking')
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<View>(readView)
  const [config, setConfig] = useState(INITIAL)

  useEffect(() => {
    const load = async () => {
      try {
        const m = await api.meta()
        if (m.demo) applyDemoKeys()
        setMeta(m)
        await api.me()
        setAccess('ok')
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) setAccess('needed')
        else setError('The decision engine is not reachable. Start it with “adie serve”.')
      }
    }
    void load()
  }, [])
  useEffect(() => {
    const follow = () => setView(readView())
    addEventListener('hashchange', follow)
    return () => removeEventListener('hashchange', follow)
  }, [])

  if (error) return <p className="error banner">{error}</p>
  if (!meta || access === 'checking') return <p className="empty loading">Connecting</p>
  if (access === 'needed') return <SignIn onDone={() => setAccess('ok')} />
  return (
    <>
      <header className="topbar">
        <h1>
          ADIE <span>Command Center</span>
        </h1>
        <nav>
          {(Object.keys(VIEWS) as View[]).map((v) => (
            <a key={v} href={`#${v}`} aria-current={v === view ? 'page' : undefined}>
              {VIEWS[v]}
            </a>
          ))}
        </nav>
        <p className="reasoner" title="What reasons behind the agents">
          <i className={meta.reasoner.is_llm ? 'llm' : ''} />
          {meta.reasoner.label}
        </p>
      </header>
      {/* Views stay mounted so that a running mission survives a change of tab. */}
      <div hidden={view !== 'mission'}>
        <MissionView
          meta={meta}
          config={config}
          onConfig={setConfig}
          visible={view === 'mission'}
        />
      </div>
      <div hidden={view !== 'compare'}>
        <CompareView
          meta={meta}
          config={config}
          onConfig={setConfig}
          visible={view === 'compare'}
        />
      </div>
      {view === 'research' && <ResearchView meta={meta} />}
    </>
  )
}

function SignIn({ onDone }: { onDone: () => void }) {
  const [work, setWork] = useState('')
  const [approve, setApprove] = useState('')
  const [error, setError] = useState<string | null>(null)
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setKeys(work, approve)
    try {
      await api.me()
      onDone()
    } catch {
      setError('This analyst key is not accepted.')
    }
  }
  return (
    <form className="panel signin" onSubmit={submit}>
      <h1>ADIE Command Center</h1>
      <label className="field">
        <span>Analyst key</span>
        <input type="password" required value={work} onChange={(e) => setWork(e.target.value)} />
      </label>
      <label className="field">
        <span>Approver key (optional)</span>
        <input type="password" value={approve} onChange={(e) => setApprove(e.target.value)} />
        <small>Needed to answer approval requests. It must belong to another person.</small>
      </label>
      {error && <p className="error">{error}</p>}
      <button className="primary">Sign in</button>
    </form>
  )
}
