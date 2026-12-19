import type {
  AuditReport,
  AuditRequest,
  ClosedEvent,
  IngestResult,
  Meta,
  MissionConfig,
  PolicyRule,
  RunEvent,
  RunRow,
  Study,
} from './types'

/** Starting runs and approving them are separate duties, so they use separate keys. */
const keys = {
  work: sessionStorage.getItem('adie.work') ?? '',
  approve: sessionStorage.getItem('adie.approve') ?? '',
}

export function setKeys(work: string, approve: string) {
  keys.work = work
  keys.approve = approve
  sessionStorage.setItem('adie.work', work)
  sessionStorage.setItem('adie.approve', approve)
}

export function useDemoKeys() {
  keys.work = 'demo-analyst'
  keys.approve = 'demo-approver'
}

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init: RequestInit = {}, key = keys.work): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'X-API-Key': key, 'Content-Type': 'application/json' },
  })
  if (!response.ok) throw new ApiError(response.status, await readError(response))
  return response.json() as Promise<T>
}

async function readError(response: Response): Promise<string> {
  const fallback = `Request failed (${response.status})`
  try {
    const { detail } = await response.json()
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map((d) => d.msg).join('. ')
    return fallback
  } catch {
    return fallback
  }
}

const post = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) })

export const api = {
  meta: () => request<Meta>('/api/meta'),
  me: () => request<{ name: string; role: string }>('/api/me'),
  runs: () => request<RunRow[]>('/api/runs?limit=30'),
  start: (config: MissionConfig) => request<{ id: string }>('/api/runs', post(config)),
  approve: (id: string, approved: boolean, note: string) =>
    request(`/api/runs/${id}/approval`, post({ approved, note }), keys.approve),
  replay: (id: string) =>
    request<{ identical: boolean; original_digest: string; replay_digest: string }>(
      `/api/runs/${id}/replay`,
      { method: 'POST' },
    ),
  policies: (domain: string) => request<PolicyRule[]>(`/api/policies/${domain}`),
  ingest: (name: string, nodes_csv: string, edges_csv: string) =>
    request<IngestResult>('/api/ingest', post({ name, nodes_csv, edges_csv })),
  audit: (body: AuditRequest) => request<AuditReport>('/api/audits', post(body)),
  studies: () => request<Study[]>('/api/experiments'),
}

/** Reads a run's event stream. Uses fetch because EventSource cannot send a key header. */
export async function* streamRun(
  id: string,
  signal: AbortSignal,
): AsyncGenerator<RunEvent | ClosedEvent> {
  const response = await fetch(`/api/runs/${id}/events`, {
    headers: { 'X-API-Key': keys.work },
    signal,
  })
  if (!response.ok || !response.body) {
    throw new ApiError(response.status, await readError(response))
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) return
    buffer += value
    const chunks = buffer.split('\n\n')
    buffer = chunks.pop() ?? ''
    for (const chunk of chunks) {
      if (chunk.startsWith('data: ')) yield JSON.parse(chunk.slice(6))
    }
  }
}
