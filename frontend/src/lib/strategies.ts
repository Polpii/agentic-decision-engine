/**
 * Chart colours follow the strategy, never its rank, so a strategy keeps its colour on every
 * chart. References that nobody would deploy are neutral. The eight hues were validated for
 * colour vision deficiencies on the panel surface (#10141b).
 */
export const STRATEGY_COLOR: Record<string, string> = {
  hybrid: '#338ced',
  greedy_mc: '#e76624',
  single_agent: '#00a888',
  cem: '#d28e05',
  llm_only: '#e24d8b',
  multi_agent: '#0aac23',
  rule_based: '#9887ef',
  milp: '#eb6263',
  noop: '#7d8797',
  clairvoyant: '#b9c1cd',
}

export const strategyColor = (key: string) => STRATEGY_COLOR[key] ?? '#7d8797'
