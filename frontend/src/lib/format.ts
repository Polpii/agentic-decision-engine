export const percent = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`

export const signed = (x: number, digits = 3) =>
  `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(digits)}`

export function compact(x: number): string {
  if (Math.abs(x) < 10_000) return Math.round(x).toLocaleString('en-US')
  return new Intl.NumberFormat('en-US', {
    notation: 'compact',
    maximumFractionDigits: 1,
  }).format(x)
}

export function duration(ms: number): string {
  if (ms === 0) return '0'
  if (ms < 1) return '<1 ms'
  if (ms < 1000) return `${Math.round(ms)} ms`
  if (ms < 90_000) return `${(ms / 1000).toFixed(1)} s`
  return `${Math.round(ms / 60_000)} min`
}

export const pValue = (p: number) => (p < 0.0001 ? '< 0.0001' : p.toFixed(p < 0.01 ? 4 : 2))

/** Round tick values covering [0, max] or [min, max]. */
export function ticks(min: number, max: number, count = 4): number[] {
  const raw = (max - min) / count
  if (!(raw > 0)) return [min]
  const power = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let t = Math.ceil(min / step - 1e-9) * step; t <= max + step * 1e-6; t += step) {
    out.push(Math.abs(t) < step * 1e-6 ? 0 : t)
  }
  return out
}
