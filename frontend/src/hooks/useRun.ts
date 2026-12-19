import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, streamRun } from '../api'
import { buildModel, type RunModel } from '../lib/model'
import type { ClosedEvent, MissionConfig, RunEvent } from '../types'

export interface Run {
  id: string | null
  model: RunModel | null
  error: string | null
  start: (config: MissionConfig) => Promise<void>
  open: (id: string) => void
}

/** Starts or opens a run and follows its event stream. */
export function useRun(): Run {
  const [id, setId] = useState<string | null>(null)
  const [events, setEvents] = useState<RunEvent[]>([])
  const [closed, setClosed] = useState<ClosedEvent>()
  const [error, setError] = useState<string | null>(null)
  const controller = useRef<AbortController>(null)

  const open = useCallback((runId: string) => {
    controller.current?.abort()
    const abort = new AbortController()
    controller.current = abort
    setId(runId)
    setEvents([])
    setClosed(undefined)
    setError(null)
    const received: RunEvent[] = []
    let frame = 0
    const flush = () => {
      frame = 0
      if (!abort.signal.aborted) setEvents([...received])
    }
    const follow = async () => {
      try {
        for await (const event of streamRun(runId, abort.signal)) {
          if (event.type === 'closed') {
            flush()
            setClosed(event)
            if (event.error) setError(event.error)
          } else {
            received.push(event)
            // A timer, not an animation frame, so that a background tab keeps up.
            frame ||= window.setTimeout(flush, 16)
          }
        }
      } catch (e) {
        if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e))
      }
    }
    void follow()
  }, [])

  const start = useCallback(
    async (config: MissionConfig) => {
      setError(null)
      try {
        open((await api.start(config)).id)
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      }
    },
    [open],
  )

  useEffect(() => () => controller.current?.abort(), [])
  const model = useMemo(() => buildModel(events, closed), [events, closed])
  return { id, model, error, start, open }
}

export interface Playback {
  step: number
  playing: boolean
  speed: number
  seek: (step: number) => void
  toggle: () => void
  setSpeed: (speed: number) => void
}

const STEP_MS = 620
const DECISION_MS = 1900

/** A playhead that advances over the available steps and lingers on decisions. */
export function usePlayback(
  key: string | null,
  available: number,
  total: number,
  decisions: number[],
): Playback {
  const [state, setState] = useState({ key, step: 0, playing: true })
  const [speed, setSpeed] = useState(1)
  if (state.key !== key) setState({ key, step: 0, playing: true })
  const { step, playing } = state
  const onDecision = decisions.includes(step)

  useEffect(() => {
    if (!playing || step >= available) return
    const wait = (onDecision ? DECISION_MS : STEP_MS) / speed
    const timer = setTimeout(() => setState((s) => ({ ...s, step: s.step + 1 })), wait)
    return () => clearTimeout(timer)
  }, [playing, step, available, speed, onDecision])

  const ended = step >= total && total > 0
  return {
    step,
    playing: playing && !ended,
    speed,
    setSpeed,
    seek: (next) =>
      setState((s) => ({ ...s, step: Math.max(0, Math.min(available, next)), playing: false })),
    toggle: () =>
      setState((s) => (ended ? { ...s, step: 0, playing: true } : { ...s, playing: !s.playing })),
  }
}
