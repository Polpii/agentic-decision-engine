"""A budgeted search for the most damaging pair of entry points.

The audit already measures every pair of the eight most harmful single entry points (see
``attack.worst_pair``). That is thorough but spends many simulations, and the eight best
singles often overlap: the worst *pair* may join a strong entry point with one that reaches a
different part of the system, which need not rank highly on its own.

This module asks a narrower question, the one pre-registered in docs/audit.md: given a fixed
budget of simulations, can a search find a more damaging pair than the obvious baselines spend
the same budget to find? The baselines are the two best singles, random pairs, and a greedy
search. No model takes part; if the search wins, it stays and an agent would only explain it.

Every method returns one pair and the rollouts it spent. The study in research/attacker_study.py
then judges all the returned pairs together on fresh random numbers, so the comparison is about
which pair each method *chose*, not about estimation noise left in its own measurements.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from adie.audit.attack import AttackSimulator, Outcome
from adie.core.rng import stream


@dataclass(frozen=True)
class Found:
    """A pair of entry-point indices a method chose, and what it cost to choose it."""

    pair: tuple[int, int]
    rollouts: int


class _Budget:
    """Counts rollouts spent and refuses a measurement that would overrun."""

    def __init__(self, sim: AttackSimulator, total: int) -> None:
        self.sim = sim
        self.total = total
        self.spent = 0

    def left(self) -> int:
        return max(0, self.total - self.spent)

    def run(self, pairs: Sequence[Sequence[int]], *, n_sims: int, channel: str) -> Outcome:
        n_sims = max(1, min(n_sims, self.left() // max(1, len(pairs))))
        out = self.sim.run(pairs, n_sims=n_sims, channel=channel)
        self.spent += len(pairs) * n_sims
        return out


def _singles(budget: _Budget, *, n_sims: int) -> Outcome:
    """Measure every single entry point, within the budget."""
    n = budget.sim.system.n
    return budget.run([[i] for i in range(n)], n_sims=n_sims, channel="attacker-singles")


def _candidates(
    single: Outcome, weight: np.ndarray, *, top: int, limit: int
) -> list[tuple[int, int]]:
    """Promising pairs: the strongest singles, and each one's best complement.

    A pair's coverage proxy is the weighted chance that *either* entry point reaches a node,
    ``1 - (1 - r_i)(1 - r_j)`` averaged by criticality. It rewards pairs that reach different
    critical nodes, so the pool reaches past the strongest singles on its own.
    """
    n = single.reached.shape[0]
    strong = [int(i) for i in np.argsort(-single.mean_lost(), kind="stable")[: min(top, n)]]
    miss = 1 - single.reached  # (node, node): chance each attack does NOT reach each node
    pairs: set[tuple[int, int]] = set()
    for a in strong:
        for b in strong:
            if a < b:
                pairs.add((a, b))
        cover = (1 - miss[a] * miss) @ weight  # coverage proxy of (a, j) for every j
        cover[a] = -1
        mate = int(np.argmax(cover))
        pairs.add((a, mate) if a < mate else (mate, a))
    ranked = sorted(pairs, key=lambda p: -float((1 - miss[p[0]] * miss[p[1]]) @ weight))
    return ranked[:limit]


def attacker(sim: AttackSimulator, *, budget: int, probe: int = 24, pool: int = 16) -> Found:
    """Coverage-guided candidates, then successive halving to spend the budget on the best.

    ``probe`` simulations per single build the candidate pool; the rest of the budget goes to a
    halving tournament that keeps the better half each round and doubles its simulations, so a
    round costs about the same as the one before and the schedule fills the budget.
    """
    b = _Budget(sim, budget)
    single = _singles(b, n_sims=probe)
    survivors = _candidates(single, sim.system.weight, top=6, limit=pool)
    if len(survivors) == 1:
        return Found(survivors[0], b.spent)

    # Each halving round spends about len*n_sims; there are ~log2(pool) of them. Split what is
    # left across them so the search uses its budget instead of stopping early on a few sims.
    rounds = max(1, int(np.log2(len(survivors))))
    n_sims, rnd = max(8, b.left() // (len(survivors) * rounds)), 0
    while len(survivors) > 1 and b.left() >= 2 * len(survivors):
        out = b.run(survivors, n_sims=n_sims, channel=f"attacker-halve-{rnd}")
        order = np.argsort(-out.mean_lost(), kind="stable")
        survivors = [survivors[int(k)] for k in order[: max(1, len(survivors) // 2)]]
        n_sims, rnd = n_sims * 2, rnd + 1
    if len(survivors) > 1 and b.left() > 0:
        out = b.run(survivors, n_sims=b.left(), channel="attacker-final")
        survivors = [survivors[int(np.argmax(out.mean_lost()))]]
    return Found(survivors[0], b.spent)


def two_best(sim: AttackSimulator, *, budget: int) -> Found:
    """Baseline: the two single entry points that lose the most on their own."""
    b = _Budget(sim, budget)
    single = _singles(b, n_sims=max(1, budget // max(1, sim.system.n)))
    a, c = (int(i) for i in np.argsort(-single.mean_lost(), kind="stable")[:2])
    return Found((a, c) if a < c else (c, a), b.spent)


def random_pairs(sim: AttackSimulator, *, budget: int, seed: int, draws: int = 16) -> Found:
    """Baseline: evaluate random distinct pairs and keep the one that looks worst."""
    b, n = _Budget(sim, budget), sim.system.n
    rng = stream(seed, "attacker-random")
    seen: set[tuple[int, int]] = set()
    while len(seen) < min(draws, n * (n - 1) // 2):
        a, c = (int(x) for x in rng.choice(n, 2, replace=False))
        seen.add((a, c) if a < c else (c, a))
    pairs = list(seen)
    out = b.run(pairs, n_sims=max(1, budget // len(pairs)), channel="attacker-random")
    return Found(pairs[int(np.argmax(out.mean_lost()))], b.spent)


def greedy(sim: AttackSimulator, *, budget: int) -> Found:
    """Baseline: best single, then the node that adds the most damage beside it."""
    b, n = _Budget(sim, budget), sim.system.n
    single = _singles(b, n_sims=max(1, (budget // 2) // max(1, n)))
    first = int(np.argmax(single.mean_lost()))
    rest = [j for j in range(n) if j != first]
    out = b.run(
        [[first, j] for j in rest],
        n_sims=max(1, b.left() // max(1, len(rest))),
        channel="attacker-greedy",
    )
    second = rest[int(np.argmax(out.mean_lost()))]
    a, c = sorted((first, second))
    return Found((a, c), b.spent)
