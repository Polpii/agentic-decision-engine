"""Declarative scenario generation shared by all simulated environments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from adie.core.model import Edge, Node, SystemGraph
from adie.core.rng import stream
from adie.core.world import Shock

Range = tuple[float, float]


@dataclass(frozen=True)
class KindSpec:
    """How one kind of node is generated. ``share`` is its fraction of the network."""

    kind: str
    label: str
    layer: int
    share: float
    criticality: Range
    hazard: Range
    vulnerability: Range
    recovery: Range
    minimum: int = 1
    failed_service: float = 0.0
    buffer: Range = (0.0, 0.0)
    cost_factor: Range = (0.8, 1.2)
    group_size: int = 0  # 0: no redundancy group
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class LinkSpec:
    """Each target-kind node receives ``fan_in`` links from random source-kind nodes."""

    source: str
    target: str
    kind: str
    fan_in: int
    propagation: Range
    dependency: Range


@dataclass(frozen=True)
class ShockSpec:
    label: str
    window: tuple[float, float]  # share of the episode during which it may strike
    target_kinds: tuple[str, ...] = ()
    n_targets: int = 0
    hazard_scale: float = 1.0
    edge_scale: float = 1.0


@dataclass(frozen=True)
class Scenario:
    graph: SystemGraph
    initial_failures: tuple[str, ...]
    shocks: tuple[Shock, ...]


@dataclass(frozen=True)
class Environment:
    key: str
    title: str
    summary: str
    failed_term: str  # what "failed" means in this domain
    action_names: dict[str, str]
    kinds: Sequence[KindSpec]
    links: Sequence[LinkSpec]
    shocks: Sequence[ShockSpec]
    entry_kinds: tuple[str, ...]
    load_coupling: float = 0.0

    def generate(self, *, size: int, steps: int, seed: int) -> Scenario:
        """Generate a scenario. The same arguments always give the same scenario."""
        rng = stream(seed, "scenario", self.key, size)

        def draw(r: Range) -> float:
            return round(float(rng.uniform(*r)), 4)

        nodes: list[Node] = []
        by_kind: dict[str, list[str]] = {}
        for spec, count in zip(self.kinds, self._counts(size), strict=True):
            for i in range(count):
                node_id = f"{spec.kind}-{i + 1}"
                group = f"{spec.kind}-g{i // spec.group_size + 1}" if spec.group_size else None
                nodes.append(
                    Node(
                        id=node_id,
                        name=f"{spec.label} {i + 1}" if count > 1 else spec.label,
                        kind=spec.kind,
                        layer=spec.layer,
                        group=group,
                        tags=list(spec.tags),
                        criticality=draw(spec.criticality),
                        hazard=draw(spec.hazard),
                        vulnerability=draw(spec.vulnerability),
                        recovery=draw(spec.recovery),
                        failed_service=spec.failed_service,
                        buffer=draw(spec.buffer),
                        cost_factor=draw(spec.cost_factor),
                    )
                )
                by_kind.setdefault(spec.kind, []).append(node_id)

        edges: dict[tuple[str, str], Edge] = {}
        for link in self.links:
            for target in by_kind[link.target]:
                pool = [s for s in by_kind[link.source] if s != target]
                if not pool:
                    continue
                picks = rng.choice(len(pool), size=min(link.fan_in, len(pool)), replace=False)
                for k in picks:
                    pair = (pool[int(k)], target)
                    edges.setdefault(
                        pair,
                        Edge(
                            source=pair[0],
                            target=pair[1],
                            kind=link.kind,
                            propagation=draw(link.propagation),
                            dependency=draw(link.dependency),
                        ),
                    )

        entry = [n for kind in self.entry_kinds for n in by_kind[kind]]
        n_initial = min(len(entry), max(2, round(size / 15)))
        initial = [entry[int(i)] for i in rng.choice(len(entry), n_initial, replace=False)]
        graph = SystemGraph(
            name=f"{self.title} #{seed}",
            domain=self.key,
            nodes=nodes,
            edges=list(edges.values()),
            load_coupling=self.load_coupling,
        )
        return Scenario(graph, tuple(initial), tuple(self._shocks(rng, by_kind, steps)))

    def _counts(self, size: int) -> list[int]:
        """Split ``size`` across kinds by largest remainder, honouring the minimums."""
        minimum = sum(k.minimum for k in self.kinds)
        if size < minimum:
            raise ValueError(f"{self.key} needs at least {minimum} nodes, got {size}")
        ideal = np.array([k.share for k in self.kinds]) * size
        counts = np.maximum(np.floor(ideal).astype(int), [k.minimum for k in self.kinds])
        while counts.sum() < size:
            counts[int(np.argmax(ideal - counts))] += 1
        while counts.sum() > size:
            slack = counts - ideal - 1e3 * (counts <= [k.minimum for k in self.kinds])
            counts[int(np.argmax(slack))] -= 1
        return [int(c) for c in counts]

    def _shocks(
        self, rng: np.random.Generator, by_kind: dict[str, list[str]], steps: int
    ) -> list[Shock]:
        out = []
        for spec in self.shocks:
            lo, hi = (round(x * steps) for x in spec.window)
            pool = [n for kind in spec.target_kinds for n in by_kind[kind]]
            picks = rng.choice(len(pool), min(spec.n_targets, len(pool)), replace=False)
            out.append(
                Shock(
                    step=int(rng.integers(lo, max(hi, lo + 1))),
                    label=spec.label,
                    targets=[pool[int(i)] for i in picks],
                    hazard_scale=spec.hazard_scale,
                    edge_scale=spec.edge_scale,
                )
            )
        return out
