import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY } from 'd3-force'
import type { SystemGraph } from '../types'

export interface Point {
  x: number
  y: number
}

/**
 * Layered force layout: the dependency layer sets the column, forces spread nodes within it.
 * Deterministic, and returned in unit coordinates so that resizing never reshuffles nodes.
 */
export function layoutGraph(graph: SystemGraph, aspect = 1.7): Map<string, Point> {
  const layers = Math.max(1, ...graph.nodes.map((n) => n.layer))
  const width = 1000
  const height = width / aspect
  const column = (layer: number) => ((layer + 0.5) / (layers + 1)) * width
  const seen = new Map<number, number>()
  const sizes = new Map<number, number>()
  for (const n of graph.nodes) sizes.set(n.layer, (sizes.get(n.layer) ?? 0) + 1)
  const nodes = graph.nodes.map((n) => {
    const k = seen.get(n.layer) ?? 0
    seen.set(n.layer, k + 1)
    return {
      id: n.id,
      layer: n.layer,
      x: column(n.layer) + ((k % 3) - 1) * 28,
      y: ((k + 0.5) / (sizes.get(n.layer) ?? 1)) * height,
    }
  })
  const links = graph.edges.map((e) => ({ source: e.source, target: e.target }))
  const spacing = Math.sqrt((width * height) / nodes.length)
  forceSimulation(nodes)
    .force('x', forceX<(typeof nodes)[number]>((n) => column(n.layer)).strength(0.35))
    .force('y', forceY(height / 2).strength(0.05))
    .force('charge', forceManyBody().strength(-spacing * 2.6))
    .force('collide', forceCollide(spacing * 0.42))
    .force(
      'link',
      forceLink<(typeof nodes)[number], (typeof links)[number]>(links)
        .id((n) => n.id)
        .strength(0.03),
    )
    .stop()
    .tick(320)
  const xs = nodes.map((n) => n.x)
  const ys = nodes.map((n) => n.y)
  const scale = (v: number, all: number[]) => {
    const low = Math.min(...all)
    return (v - low) / Math.max(1e-6, Math.max(...all) - low)
  }
  return new Map(nodes.map((n) => [n.id, { x: scale(n.x, xs), y: scale(n.y, ys) }]))
}
