"""Overloads from a DC power flow, as a hidden cause of bus failures on the public grids.

A bus that has failed or that operators have isolated is out of the network: its lines are open
and its demand and generation are lost. Within every island that remains, generation is scaled to
serve the demand, or the demand is shed in proportion where the island cannot produce enough. A
DC power flow then gives the flow on every line. A line carrying more than its rating adds hazard
to the two buses at its ends, in proportion to the overload. Ratings are the flow of the intact
grid times (1 + margin), with a floor for lines that carry little in the intact grid, a common
rule for cascade models when ratings are missing or not comparable between cases.

The object has the interface of :class:`adie.core.mechanism.Mechanism` that the world and the
planners' simulator use (``groups``, ``strikes``, ``hazard``), so it can replace a hidden cause in
the world, or stand for the truth in a simulator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from adie.core.interventions import Effects
from adie.core.model import F32, CompiledSystem

GRIDS = Path(__file__).parent / "grids" / "physics"
FLOOR = 0.25  # floor of a rating, as a share of the mean flow of the intact grid


@dataclass
class Physics:
    ends: np.ndarray  # (line, 2) bus indices in the order of the compiled system
    susceptance: np.ndarray  # (line,)
    demand: np.ndarray  # (bus,) MW
    output: np.ndarray  # (bus,) MW in the intact grid
    capacity: np.ndarray  # (bus,) MW
    strength: float  # hazard per unit of overload on a line, added to both its ends
    margin: float
    rating: np.ndarray = field(init=False)
    #: Share of demand not served, recorded at each call on a single state (the world's).
    shed: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.demand)
        self.incidence = np.zeros((len(self.ends), n))
        self.incidence[np.arange(len(self.ends)), self.ends[:, 0]] = 1
        self.incidence[np.arange(len(self.ends)), self.ends[:, 1]] = -1
        self.rating = np.ones(len(self.ends))
        flow, _ = self.flows(np.zeros((1, n), bool))
        base = np.abs(flow[0])
        self.rating = (1 + self.margin) * np.maximum(base, FLOOR * base.mean())

    @classmethod
    def load(cls, key: str, system: CompiledSystem, strength: float, margin: float) -> Physics:
        data = json.loads((GRIDS / f"{key}.json").read_text(encoding="utf-8"))
        index = {int(i.split("-")[1]): k for k, i in enumerate(system.ids)}
        bus = {index[b["bus"]]: b for b in data["buses"]}
        n = system.n

        def column(name: str) -> np.ndarray:
            return np.array([bus[k][name] for k in range(n)], float)

        return cls(
            ends=np.array([[index[ln["from"]], index[ln["to"]]] for ln in data["lines"]]),
            susceptance=np.array([ln["susceptance"] for ln in data["lines"]], float),
            demand=column("demand_mw"),
            output=column("output_mw"),
            capacity=column("capacity_mw"),
            strength=strength,
            margin=margin,
        )

    # The interface of a hidden cause.
    groups = 0

    def strikes(self, uniforms: np.ndarray) -> np.ndarray:
        return np.zeros(uniforms.shape, F32)

    def __bool__(self) -> bool:
        return True  # also at strength 0, so that the demand not served is recorded

    def hazard(self, failed: np.ndarray, effects: Effects, strikes: np.ndarray) -> np.ndarray:
        shape = np.broadcast_shapes(failed.shape, effects.flow.shape)
        out = (np.broadcast_to(failed, shape) > 0) | (np.broadcast_to(effects.flow, shape) < 1)
        flat = out.reshape(-1, shape[-1])
        flow, served = self.flows(flat)
        if len(shape) == 1:
            self.shed.append(1 - served[0] / self.demand.sum())
        over = np.maximum(np.abs(flow) / self.rating - 1, 0)
        return (self.strength * over @ np.abs(self.incidence)).reshape(shape).astype(F32)

    def flows(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Line flows and served demand for a batch of sets of buses out of the network."""
        batch, n = out.shape
        live = ~out[:, self.ends[:, 0]] & ~out[:, self.ends[:, 1]]  # (batch, line)
        b, k = np.nonzero(live)
        a, c = self.ends[k, 0] + b * n, self.ends[k, 1] + b * n
        graph = coo_matrix((np.ones(len(k)), (a, c)), shape=(batch * n, batch * n))
        islands, label = connected_components(graph, directed=False)
        up = ~out
        gen, load, cap = (
            np.where(up, x, 0).ravel() for x in (self.output, self.demand, self.capacity)
        )
        total_gen = np.bincount(label, gen, islands)
        total_load = np.bincount(label, load, islands)
        total_cap = np.bincount(label, cap, islands)
        made = np.minimum(total_load, total_cap)  # what each island produces
        by_output = np.where(total_gen > 0, made / np.maximum(total_gen, 1e-12), 0)[label] * gen
        by_capacity = np.where(total_cap > 0, made / np.maximum(total_cap, 1e-12), 0)[label] * cap
        produced = np.where((total_gen > 0)[label], by_output, by_capacity)
        served = np.where(total_load > 0, made / np.maximum(total_load, 1e-12), 0)[label] * load
        injection = (produced - served).reshape(batch, n)
        # One bus of each island fixes its angle.
        first = np.full(islands, batch * n)
        np.minimum.at(first, label, np.arange(batch * n))
        ref = (np.arange(batch * n) == first[label]).reshape(batch, n)
        weights = live * self.susceptance  # (batch, line)
        i, j = self.ends[:, 0], self.ends[:, 1]
        cells = np.concatenate([i * n + i, j * n + j, i * n + j, j * n + i])  # (4 * line,)
        signs = np.concatenate([weights, weights, -weights, -weights], axis=1)  # (batch, 4 * line)
        where = (np.arange(batch)[:, None] * n * n + cells[None, :]).ravel()
        lap = np.bincount(where, signs.ravel(), batch * n * n).reshape(batch, n, n)
        keep = ~ref
        lap = lap * keep[:, :, None] * keep[:, None, :]
        lap[:, np.arange(n), np.arange(n)] += ref
        angle = np.linalg.solve(lap, np.where(ref, 0, injection)[..., None])[..., 0]
        flow = weights * (angle @ self.incidence.T)
        return flow, served.reshape(batch, n).sum(axis=1)
