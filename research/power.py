"""What a grid serves after buses are lost, from a DC power flow with line trips.

The second power-flow world of the paper, after reviews of the first (research/physics.py):

- A bus that has failed or that operators have isolated is out of the network with its lines,
  demand and generation, as before. Overloads no longer destroy buses: they trip lines.
- In every island, units first keep their output of the case; a deficit is taken up in proportion
  to the headroom of each unit up to its maximum output, and a surplus is cut in proportion to
  output. Demand an island cannot produce is shed in proportion.
- Lines whose flow exceeds their rating trip, all at once, and the flow is solved again, until no
  line is overloaded: a quasi-static cascade of overloads, as in the DC cascade models of the
  power-systems literature. Lines are closed again by the next step.
- Ratings are rateA from the case. Where the case has none (IEEE 14 and 57), the rating of a line is
  the largest flow it carries in the intact grid or after the loss of any one other line, so that
  the intact grid is secure against any single line outage, the usual planning criterion. Where a
  rated line carries more than its rateA in the intact grid with this dispatch, its rating is that
  flow, so that nothing trips in the intact grid.

The result is the share of its island's demand that each bus serves: 0 for a bus out of the
network. It multiplies the service of every bus, in the world and, for a planner that knows the
physics, in its simulator (:meth:`adie.core.mechanism.Mechanism.served`). The planners of the
earlier studies, which do not know it, believe that an isolated bus keeps part of its service.

``load`` scales demand and the output of the case together, to stress the grid.

``feedback`` (the third power-flow world, research/feedback_grids.py) lets the physics cause
failures: during a step, every line that the cascade trips adds ``feedback`` to the hazard of each
bus at its ends that is still in the network, as damage from the fault and the misoperation of
protection. Without it, the physics changes what buses serve but never which buses fail.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from adie.core.interventions import Effects
from adie.core.model import F32, CompiledSystem

GRIDS = Path(__file__).parent / "grids" / "power"
ROUNDS = 30  # rounds of trips, far more than any cascade here needs


@dataclass
class Grid:
    """The electrical data of one grid, in the order of a compiled system."""

    ends: np.ndarray  # (line, 2)
    susceptance: np.ndarray  # (line,)
    demand: np.ndarray  # (bus,) MW
    output: np.ndarray  # (bus,) MW in the case
    capacity: np.ndarray  # (bus,) MW
    rating: np.ndarray  # (line,) MW, 0 where the case has none

    def __post_init__(self) -> None:
        n, m = len(self.demand), len(self.ends)
        self.incidence = np.zeros((m, n))
        self.incidence[np.arange(m), self.ends[:, 0]] = 1
        self.incidence[np.arange(m), self.ends[:, 1]] = -1

    def solve(
        self, out: np.ndarray, open_: np.ndarray, load: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Flows (batch, line), served share of each bus (batch, bus) and lines live.

        ``out`` is (batch, bus) buses out of the network; ``open_`` is (batch, line) lines open.
        """
        batch, n = out.shape
        live = ~out[:, self.ends[:, 0]] & ~out[:, self.ends[:, 1]] & ~open_
        b, k = np.nonzero(live)
        a, c = self.ends[k, 0] + b * n, self.ends[k, 1] + b * n
        graph = coo_matrix((np.ones(len(k)), (a, c)), shape=(batch * n, batch * n))
        islands, label = connected_components(graph, directed=False)
        up = ~out
        demand = np.where(up, load * self.demand, 0).ravel()
        cap = np.where(up, self.capacity, 0).ravel()
        base = np.minimum(np.where(up, load * self.output, 0).ravel(), cap)
        d = np.bincount(label, demand, islands)
        g = np.bincount(label, base, islands)
        c_ = np.bincount(label, cap, islands)
        made = np.minimum(d, c_)
        cut = np.where(g > 0, np.minimum(made / np.maximum(g, 1e-12), 1), 0)
        extra = np.where(c_ > g, np.maximum(made - g, 0) / np.maximum(c_ - g, 1e-12), 0)
        produced = base * cut[label] + (cap - base) * extra[label]
        share = np.where(d > 0, made / np.maximum(d, 1e-12), 1.0)[label]
        injection = (produced - demand * share).reshape(batch, n)
        first = np.full(islands, batch * n)
        np.minimum.at(first, label, np.arange(batch * n))
        ref = (np.arange(batch * n) == first[label]).reshape(batch, n)
        weights = live * self.susceptance
        i, j = self.ends[:, 0], self.ends[:, 1]
        cells = np.concatenate([i * n + i, j * n + j, i * n + j, j * n + i])
        signs = np.concatenate([weights, weights, -weights, -weights], axis=1)
        where = (np.arange(batch)[:, None] * n * n + cells[None, :]).ravel()
        lap = np.bincount(where, signs.ravel(), batch * n * n).reshape(batch, n, n)
        keep = ~ref
        lap = lap * keep[:, :, None] * keep[:, None, :]
        lap[:, np.arange(n), np.arange(n)] += ref
        angle = np.linalg.solve(lap, np.where(ref, 0, injection)[..., None])[..., 0]
        flow = weights * (angle @ self.incidence.T)
        served = np.where(up, share.reshape(batch, n), 0.0)
        return flow, served, live


@cache
def grid(key: str, ids: tuple[str, ...]) -> Grid:
    data = json.loads((GRIDS / f"{key}.json").read_text(encoding="utf-8"))
    index = {int(i.split("-")[1]): k for k, i in enumerate(ids)}
    bus = {index[b["bus"]]: b for b in data["buses"]}

    def column(name: str) -> np.ndarray:
        return np.array([bus[k][name] for k in range(len(ids))], float)

    lines = data["lines"]
    g = Grid(
        ends=np.array([[index[ln["from"]], index[ln["to"]]] for ln in lines]),
        susceptance=np.array([ln["susceptance"] for ln in lines], float),
        demand=column("demand_mw"),
        output=column("output_mw"),
        capacity=column("capacity_mw"),
        rating=np.array([ln["rating_mw"] for ln in lines], float),
    )
    n, m = len(ids), len(lines)
    intact, _, _ = g.solve(np.zeros((1, n), bool), np.zeros((1, m), bool))
    base = np.abs(intact[0])
    if (g.rating > 0).all():
        g.rating = np.maximum(g.rating, base)
    else:  # secure against any single line outage
        single, _, _ = g.solve(np.zeros((m, n), bool), np.eye(m, dtype=bool))
        g.rating = np.maximum(base, np.abs(single).max(axis=0))
    return g


CACHE = 200_000  # cascades kept per world, by the set of buses out


@dataclass
class Power:
    """The interface of a hidden cause, plus :meth:`served`. Adds hazard only with feedback."""

    grid: Grid
    trips: bool = True
    load: float = 1.0
    feedback: float = 0.0
    #: Share of demand not served and lines tripped, at each call on a single state (the world's).
    shed: list[float] = field(default_factory=list)
    tripped: list[int] = field(default_factory=list)
    _memo: dict[bytes, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)

    @classmethod
    def of(
        cls,
        key: str,
        system: CompiledSystem,
        trips: bool = True,
        load: float = 1.0,
        feedback: float = 0.0,
    ) -> Power:
        return cls(grid(key, tuple(system.ids)), trips, load, feedback)

    groups = 0

    def __bool__(self) -> bool:
        return True

    def strikes(self, uniforms: np.ndarray) -> np.ndarray:
        return np.zeros(uniforms.shape, F32)

    def hazard(self, failed: np.ndarray, effects: Effects, strikes: np.ndarray) -> np.ndarray:
        shape = np.broadcast_shapes(failed.shape, effects.flow.shape)
        if not self.feedback:
            return np.zeros(shape, F32)
        _, tripped, out = self._outcome(failed, effects, shape)
        ends = tripped.astype(F32) @ np.abs(self.grid.incidence).astype(F32)  # trips at each bus
        return (F32(self.feedback) * ends * ~out).astype(F32)

    def expected(self, belief: np.ndarray, effects: Effects) -> np.ndarray:
        return self.hazard((belief > 0.5).astype(F32), effects, np.zeros(0, F32))

    def served(self, failed: np.ndarray, effects: Effects) -> np.ndarray:
        shape = np.broadcast_shapes(failed.shape, effects.flow.shape)
        share, tripped, _ = self._outcome(failed, effects, shape)
        if len(shape) == 1:
            demand = self.grid.demand
            self.shed.append(float(1 - share @ demand / demand.sum()))
            self.tripped.append(int(tripped.sum()))
        return share.astype(F32)

    def _outcome(
        self, failed: np.ndarray, effects: Effects, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Served share of each bus, lines tripped and buses out, in the shape of the states."""
        out = (np.broadcast_to(failed, shape) > 0) | (np.broadcast_to(effects.flow, shape) < 1)
        flat = out.reshape(-1, shape[-1])
        unique, inverse = np.unique(flat, axis=0, return_inverse=True)
        keys = [np.packbits(row).tobytes() for row in unique]
        todo = [k for k, key in enumerate(keys) if key not in self._memo]
        if len(self._memo) + len(todo) > CACHE:
            self._memo.clear()
            todo = list(range(len(keys)))
        if todo:
            share, tripped = self.cascade(unique[todo])
            for row, k in enumerate(todo):
                self._memo[keys[k]] = (share[row], tripped[row])
        share = np.stack([self._memo[key][0] for key in keys])[inverse.ravel()]
        tripped = np.stack([self._memo[key][1] for key in keys])[inverse.ravel()]
        lines = len(self.grid.ends)
        return (
            share.reshape(shape),
            tripped.reshape((*shape[:-1], lines)),
            out,
        )

    def cascade(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Served share of each bus after the cascade of trips, and which lines tripped."""
        g = self.grid
        open_ = np.zeros((len(out), len(g.ends)), bool)
        for _ in range(ROUNDS):
            flow, served, live = g.solve(out, open_, self.load)
            over = live & (np.abs(flow) > g.rating * (1 + 1e-9))
            if not self.trips or not over.any():
                break
            open_ |= over
        return served, open_
