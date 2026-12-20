"""Simulated attacks on a copy of the system.

An attack starts on chosen nodes and spreads through the declared links, with the same dynamics
as missions. Spontaneous failures are switched off, so everything that is lost is lost to the
attack. Nobody defends, but nodes recover at their own rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from adie.core.dynamics import State, step
from adie.core.interventions import Action, ActionType, Effects, Persistent, action_cost
from adie.core.model import F32, CompiledSystem
from adie.core.rng import stream

#: Rollouts simulated at once. Arrays of this size stay in the processor cache.
CHUNK = 1536


@dataclass(frozen=True)
class Outcome:
    """Result of several attacks that share the same random numbers."""

    reached: np.ndarray  # (attack, node): probability of having failed at least once
    lost: np.ndarray  # (attack, sim): service lost, weighted by criticality, averaged over time

    def mean_lost(self) -> np.ndarray:
        return self.lost.mean(axis=1)

    def stderr(self) -> np.ndarray:
        return self.lost.std(axis=1, ddof=1) / np.sqrt(self.lost.shape[1])


class AttackSimulator:
    def __init__(self, system: CompiledSystem, *, steps: int, seed: int) -> None:
        self.system = system
        self.steps = steps
        self.seed = seed
        self.rollouts = 0

    def run(
        self,
        attacks: Sequence[Sequence[int]],
        *,
        n_sims: int,
        channel: str,
        defence: Sequence[Action] = (),
    ) -> Outcome:
        """Simulate each attack, given as indices of the nodes where it starts."""
        starts = np.zeros((len(attacks), 1, self.system.n), F32)
        for k, nodes in enumerate(attacks):
            starts[k, 0, list(nodes)] = 1
        return self._run(starts, n_sims, channel, defence)

    def run_anywhere(
        self, *, per_node: int, channel: str, defence: Sequence[Action] = ()
    ) -> np.ndarray:
        """Service lost per simulation when every node is the entry point ``per_node`` times."""
        starts = np.tile(np.eye(self.system.n, dtype=F32), (per_node, 1))[None]
        return self._run(starts, starts.shape[1], channel, defence).lost[0]

    def _run(
        self, starts: np.ndarray, n_sims: int, channel: str, defence: Sequence[Action]
    ) -> Outcome:
        system, n = self.system, self.system.n
        uniforms = stream(self.seed, "attack", channel, n_sims).random(
            (self.steps, 1, n_sims, n), F32
        )
        kept = Persistent.none(n).apply(system, defence)
        ones, zeros = np.ones(n, F32), np.zeros(n, F32)
        effects = Effects(
            flow=ones, hazard=kept.hazard, recovery=zeros, dependency=kept.dependency, service=ones
        )
        reached, lost = np.empty((len(starts), n)), np.empty((len(starts), n_sims), F32)
        width = max(1, CHUNK // n_sims)
        for low in range(0, len(starts), width):
            part = slice(low, low + width)
            shape = (len(starts[part]), n_sims, n)
            state = State.initial(system, np.broadcast_to(starts[part], shape))
            ever, missing = state.failed > 0, np.zeros(shape[:2], F32)
            for t in range(self.steps):
                state = step(system, state, effects, uniforms[t], hazard_scale=0.0)
                ever |= state.failed > 0
                missing += 1 - state.service @ system.weight
            reached[part], lost[part] = ever.mean(axis=1), missing / self.steps
        self.rollouts += len(starts) * n_sims
        return Outcome(reached, lost)


@dataclass(frozen=True)
class Defence:
    action: Action
    cost: float
    gain: float  # service saved on average, over attacks starting anywhere
    stderr: float


def worst_pair(sim: AttackSimulator, single: Outcome, *, n_sims: int) -> tuple[list[int], Outcome]:
    """The most damaging pair of entry points found, measured again on fresh random numbers.

    Choosing the maximum of noisy estimates overstates it, hence the second measurement.
    """
    best = np.argsort(-single.mean_lost(), kind="stable")[: min(8, sim.system.n)]
    pairs = [[int(a), int(b)] for k, a in enumerate(best) for b in best[k + 1 :]]
    found = sim.run(pairs, n_sims=n_sims // 2, channel="pairs")
    pair = pairs[int(np.argmax(found.mean_lost()))]
    return pair, sim.run([pair], n_sims=n_sims * 2, channel="confirm-pair")


def best_defences(
    sim: AttackSimulator, single: Outcome, *, per_node: int = 100, keep: int = 5
) -> list[Defence]:
    """Permanent protections that save the most service when an attack may start anywhere."""
    system = sim.system
    exposure = exposures(single.reached)
    order = np.argsort(-(exposure * system.criticality + single.mean_lost()), kind="stable")
    options = [
        Action(type=kind, target=system.ids[i])
        for i in order[:10]
        for kind in (ActionType.HARDEN, ActionType.BACKUP)
    ]

    def gains(actions: Sequence[Action], times: int, channel: str) -> list[tuple[float, float]]:
        base = sim.run_anywhere(per_node=times, channel=channel)
        out = []
        for a in actions:
            # Paired: the same attacks with the same random numbers.
            saved = base - sim.run_anywhere(per_node=times, channel=channel, defence=[a])
            out.append((float(saved.mean()), float(saved.std(ddof=1) / np.sqrt(len(saved)))))
        return out

    screened = gains(options, max(10, per_node // 4), "defence-screen")
    top = sorted(range(len(options)), key=lambda k: -screened[k][0])[:keep]
    chosen = [options[k] for k in top]
    confirmed = gains(chosen, per_node, "defence-confirm")
    found = [
        Defence(a, action_cost(system, a), gain, error)
        for a, (gain, error) in zip(chosen, confirmed, strict=True)
    ]
    return sorted(found, key=lambda d: -d.gain)


def exposures(reached: np.ndarray) -> np.ndarray:
    """Chance that each node is reached by an attack that starts on another node at random."""
    n = len(reached)
    return (reached.sum(axis=0) - np.diag(reached)) / (n - 1)


def transmission(system: CompiledSystem) -> np.ndarray:
    """Chance that a failure crosses each link before its source recovers, [source, target].

    Each step the link carries the failure with probability p and the source recovers with
    probability r, so it is carried first with probability p / (1 - (1 - p)(1 - r)).
    """
    p = -np.expm1(-system.edge_hazard.astype(float) * system.vulnerability)
    stays = (1 - p) * (1 - system.recovery.astype(float)[:, None])
    return np.divide(p, 1 - stays, out=np.zeros_like(p), where=p > 0)


def strongest_route(chance: np.ndarray, origin: int, target: int) -> list[int]:
    """The single chain of links most likely to carry a failure, or nothing if there is none.

    It is one route among others: the probability of reaching the target counts all of them.
    """
    n = len(chance)
    best, previous, left = np.zeros(n), np.full(n, -1), np.ones(n, bool)
    best[origin] = 1
    while left.any():
        here = int(np.argmax(np.where(left, best, -1)))
        if best[here] <= 0 or here == target:
            break
        left[here] = False
        through = best[here] * chance[here]
        better = left & (through > best)
        best[better], previous[better] = through[better], here
    if best[target] <= 0:
        return []
    route = [target]
    while route[-1] != origin:
        route.append(int(previous[route[-1]]))
    return route[::-1]
