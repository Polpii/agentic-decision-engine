"""Worlds that are consistent with what a decision maker has seen.

A mission hides three things: the true parameters, the state of the nodes, and the shocks. The
generator of the environments is known, so all three can be sampled from their posterior:

* parameters from the estimated system, with the error model of :class:`SensorModel`,
* states and past shocks from the sensor history, with a particle filter. Before each decision the
  parameters are refreshed by Metropolis moves, so that they stay diverse late in a mission.

Plans scored on these worlds are judged on everything that could be true, not on the planner's
simplified belief, and not on the luck of the one world that was drawn.

Only for the built-in environments: a custom system has no known generator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import log_ndtr

from adie.core.dynamics import State, failure_probability, step
from adie.core.interventions import Action, Effects, Persistent, PlanEffects
from adie.core.model import F32, CompiledSystem, SystemGraph
from adie.core.montecarlo import PlanSimulator
from adie.core.objective import ObjectiveWeights
from adie.core.rng import stream
from adie.core.world import SensorModel
from adie.environments.base import Environment

GRID = 64
MCMC_SWEEPS = 60

#: Parameter sets drawn up front. Nodes are independent of each other given the estimate, so a
#: world takes the incoming links of each node from a different set.
POOL = 512
MOVES = 3


@dataclass
class Worlds:
    """A batch of complete hypotheses. Arrays start with the world axis."""

    hazard: np.ndarray  # (w, 1, n)
    edge_hazard: np.ndarray  # (w, n, n)
    dependency: np.ndarray  # (w, n, n)
    shock_step: np.ndarray  # (w, shock)
    shock_target: np.ndarray  # (w, shock, n), bool
    hazard_factor: np.ndarray  # (shock,)
    edge_factor: np.ndarray  # (shock,)
    state: State  # (w, 1, n)

    def __len__(self) -> int:
        return len(self.hazard)

    def take(self, index: np.ndarray) -> Worlds:
        s = self.state
        return replace(
            self,
            hazard=self.hazard[index],
            edge_hazard=self.edge_hazard[index],
            dependency=self.dependency[index],
            shock_step=self.shock_step[index],
            shock_target=self.shock_target[index],
            state=State(s.failed[index], s.service[index], s.buffer[index]),
        )

    def system(self, base: CompiledSystem) -> CompiledSystem:
        return replace(
            base, hazard=self.hazard, edge_hazard=self.edge_hazard, dependency=self.dependency
        )

    def scales(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Hazard and edge multipliers during step ``t``, shocks of that step included."""
        active = self.shock_step <= t
        hazard = np.where(active, self.hazard_factor, 1).prod(axis=1)[:, None, None]
        edge = np.where(active, self.edge_factor, 1).prod(axis=1)[:, None, None]
        return hazard.astype(F32), edge.astype(F32)

    def struck(self, t: int) -> np.ndarray:
        """Nodes knocked out by a shock at step ``t``, shape (w, 1, n)."""
        return ((self.shock_step == t)[:, :, None] & self.shock_target).any(axis=1)[:, None, :]


def knock_out(system: CompiledSystem, state: State, struck: np.ndarray) -> State:
    """What :meth:`World.advance` does to the targets of a shock."""
    return State(
        np.where(struck, F32(1), state.failed),
        np.where(struck, np.minimum(state.service, system.failed_service), state.service),
        state.buffer,
    )


class PosteriorFilter:
    """Fully adapted particle filter over hidden worlds."""

    def __init__(
        self,
        environment: Environment,
        graph: SystemGraph,
        estimate: CompiledSystem,
        sensors: SensorModel,
        *,
        steps: int,
        seed: int,
        particles: int = 2048,
    ) -> None:
        # ``graph`` gives node kinds only. Its edges are the truth and must not be read here.
        self.kinds = [node.kind for node in graph.nodes]
        self.environment, self.estimate, self.sensors = environment, estimate, sensors
        self.rng = stream(seed, "posterior")
        self.t = 0
        self._log_weight = np.zeros(particles)
        self._pool = (self._hazards(POOL), *self._links(POOL))
        self._pick = self.rng.integers(POOL, size=(particles, estimate.n))
        #: Failures at every step so far, (w, n), and the interventions in force between them.
        self._path: list[np.ndarray] = []
        self._effects: list[Effects] = []
        shock_step, shock_target = self._shocks(particles, steps)
        zeros = np.zeros((particles, 1, estimate.n), F32)
        hazard, edges, dependency = self._parameters(self._pick)
        self.worlds = Worlds(
            hazard=hazard,
            edge_hazard=edges,
            dependency=dependency,
            shock_step=shock_step,
            shock_target=shock_target,
            hazard_factor=np.array([s.hazard_scale for s in environment.shocks]),
            edge_factor=np.array([s.edge_scale for s in environment.shocks]),
            state=State.initial(estimate, zeros),
        )

    # Parameters -------------------------------------------------------------------------

    def _parameters(self, pick: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Assemble worlds whose node ``j`` comes from parameter set ``pick[w, j]``."""
        hazard, edges, dependency = self._pool
        node = np.arange(self.estimate.n)
        index = (pick[:, None, :], node[:, None], node)
        return hazard[pick, node][:, None, :], edges[index], dependency[index]

    def _from_grid(
        self, low: np.ndarray, high: np.ndarray, seen: np.ndarray, size: int, *, log1m: bool = False
    ) -> np.ndarray:
        """Draw ``size`` values per parameter: uniform prior, log-normal observation ``seen``."""
        x = low + (high - low) * ((np.arange(GRID) + 0.5) / GRID)[:, None]
        value = -np.log1p(-x) if log1m else x
        sigma = max(self.sensors.parameter_sigma, 1e-3)
        logp = -0.5 * ((np.log(np.maximum(seen, 1e-12)) - np.log(value)) / sigma) ** 2
        p = np.exp(logp - logp.max(axis=0))
        cdf = np.cumsum(p / p.sum(axis=0), axis=0)
        pick = (self.rng.random((size, 1, len(low))) > cdf[None]).sum(axis=1).clip(0, GRID - 1)
        jitter = (self.rng.random(pick.shape) - 0.5) * (high - low) / GRID
        return np.take_along_axis(x, pick, axis=0) + jitter

    def _hazards(self, size: int) -> np.ndarray:
        spec = {k.kind: k.hazard for k in self.environment.kinds}
        low, high = np.array([spec[k] for k in self.kinds]).T
        return self._from_grid(low, high, self.estimate.hazard, size).astype(F32)

    def _links(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        """Edge hazards and dependencies, with the links that the estimate is missing.

        Every target has a known number of sources of each kind, so the number of missing links
        is known and only their sources have to be guessed.
        """
        n, est = self.estimate.n, self.estimate
        columns: list[int] = []
        sources: list[np.ndarray] = []
        specs = []
        seen: list[tuple[float, float]] = []
        for link in self.environment.links:
            pool_all = [i for i in range(n) if self.kinds[i] == link.source]
            for target in (j for j in range(n) if self.kinds[j] == link.target):
                pool = [i for i in pool_all if i != target]
                visible = [i for i in pool if est.edge_hazard[i, target] > 0]
                unseen = [i for i in pool if i not in visible]
                missing = min(link.fan_in, len(pool)) - len(visible)
                for i in visible:
                    columns.append(target)
                    sources.append(np.full(size, i))
                    specs.append(link)
                    seen.append(
                        (float(est.edge_hazard[i, target]), float(est.dependency[i, target]))
                    )
                if missing > 0:
                    order = self.rng.random((size, len(unseen))).argsort(axis=1)[:, :missing]
                    for k in range(missing):
                        columns.append(target)
                        sources.append(np.array(unseen)[order[:, k]])
                        specs.append(link)
                        seen.append((np.nan, np.nan))
        column, source = np.array(columns), np.stack(sources, axis=1)
        seen_edge, seen_dep = np.array(seen).T
        hidden = np.isnan(seen_edge)

        low, high = np.array([s.propagation for s in specs]).T
        prior = low + (high - low) * self.rng.random((size, len(specs)))
        drawn = self._from_grid(low, high, np.where(hidden, 1, seen_edge), size, log1m=True)
        propagation = np.where(hidden, prior, drawn)

        low, high = np.array([s.dependency for s in specs]).T
        share = self._dependencies(size, low, high, seen_dep, hidden, column)

        world = np.arange(size)[:, None]
        edges, dependency = np.zeros((2, size, n, n), F32)
        edges[world, source, column] = -np.log1p(-propagation)
        dependency[world, source, column] = share
        return edges, dependency

    def _dependencies(
        self,
        size: int,
        low: np.ndarray,
        high: np.ndarray,
        seen: np.ndarray,
        hidden: np.ndarray,
        column: np.ndarray,
    ) -> np.ndarray:
        """Metropolis sampling, because the cap on a node's total dependency couples its links."""
        sigma = max(self.sensors.parameter_sigma, 1e-3)
        fixed = (high <= 0) | (~hidden & (seen <= 0))
        informative = ~hidden & ~fixed
        target_log = np.log(np.where(informative, seen, 1))
        capped = informative & (seen >= 0.95 - 1e-6)
        member = np.zeros((len(column), self.estimate.n))
        member[np.arange(len(column)), column] = 1
        slot = np.array([int((column[:k] == c).sum()) for k, c in enumerate(column)])

        def scaled(x: np.ndarray) -> np.ndarray:
            total = x @ member
            return x * np.where(total > 0.95, 0.95 / np.maximum(total, 1e-9), 1)[:, column]

        def fit(x: np.ndarray) -> np.ndarray:
            z = (target_log - np.log(np.maximum(scaled(x), 1e-12))) / sigma
            # The estimate is clipped at 0.95, so a clipped value only says "at least that".
            logp = np.where(capped, log_ndtr(-z), -0.5 * z**2)
            return np.where(informative, logp, 0) @ member

        x = low + (high - low) * self.rng.random((size, len(low)))
        x = np.where(informative, np.clip(seen, low, high), x)
        x[:, fixed] = 0
        current = fit(x)
        width = high - low
        for sweep in range(MCMC_SWEEPS):
            for k in range(slot.max() + 1):
                moving = (slot == k) & ~fixed
                noise = self.rng.standard_normal(x.shape)
                jump = np.minimum(width, 2 * sigma * high) * (0.5 if sweep % 2 else 0.15)
                proposal = np.where(moving, x + jump * noise, x)
                inside = ((proposal >= low) & (proposal <= high)) | ~moving
                new = fit(np.where(inside, proposal, x))
                accept = np.log(self.rng.random(new.shape)) < new - current
                take = accept[:, column] & moving & inside
                x = np.where(take, proposal, x)
                current = np.where(accept, new, current)
        return scaled(x)

    def _shocks(self, size: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
        when, where = [], []
        for spec in self.environment.shocks:
            lo, hi = (round(x * steps) for x in spec.window)
            when.append(self.rng.integers(lo, max(hi, lo + 1), size))
            pool = np.array([i for i, k in enumerate(self.kinds) if k in spec.target_kinds], int)
            hit = np.zeros((size, self.estimate.n), bool)
            if spec.n_targets and len(pool):
                order = self.rng.random((size, len(pool))).argsort(axis=1)[:, : spec.n_targets]
                np.put_along_axis(hit, pool[order], True, axis=1)
            where.append(hit)
        return np.stack(when, axis=1), np.stack(where, axis=1)

    # States -----------------------------------------------------------------------------

    def _likelihood(self, reading: np.ndarray, exact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Probability of each reading if the node has failed, and if it has not."""
        s = self.sensors
        fn, fp = np.where(exact, 0.0, s.false_negative), np.where(exact, 0.0, s.false_positive)
        if_failed = np.where(reading == 1, 1 - fn, fn)
        if_healthy = np.where(reading == 1, fp, 1 - fp)
        dark = reading < 0
        return np.where(dark, 1, if_failed), np.where(dark, 1, if_healthy)

    def begin(self, reading: np.ndarray) -> None:
        """Condition on the first reading, taken before anything has spread."""
        env, n = self.environment, self.estimate.n
        entry = np.array([i for i, k in enumerate(self.kinds) if k in env.entry_kinds])
        count = min(len(entry), max(2, round(n / 15)))
        # The first reading says a lot about few nodes, so many starts are drawn and resampled.
        draws = 20 * len(self.worlds)
        order = self.rng.random((draws, len(entry))).argsort(axis=1)[:, :count]
        failed = np.zeros((draws, n), F32)
        np.put_along_axis(failed, entry[order], 1, axis=1)
        bad, good = self._likelihood(reading, np.zeros(n, bool))
        with np.errstate(divide="ignore"):
            logw = np.where(failed > 0, np.log(bad), np.log(good)).sum(axis=1)
        chosen = self._resample(logw, len(self.worlds))
        self.worlds.state = State.initial(self.estimate, failed[chosen][:, None, :])
        self._path = [failed[chosen]]

    def advance(self, effects: Effects, reading: np.ndarray, exact: np.ndarray) -> None:
        """Move one step under ``effects`` and condition on the reading that followed."""
        w = self.worlds
        system = w.system(self.estimate)
        hazard_scale, edge_scale = w.scales(self.t)
        struck = w.struck(self.t)
        fail = failure_probability(
            system, w.state.failed, effects, hazard_scale=hazard_scale, edge_scale=edge_scale
        )
        recover = np.minimum(system.recovery + effects.recovery, F32(0.95))
        down = np.where(w.state.failed > 0, 1 - recover, fail).astype(float)
        bad, good = self._likelihood(reading, exact)
        evidence = np.where(struck, bad, down * bad + (1 - down) * good)
        with np.errstate(divide="ignore", invalid="ignore"):
            self._log_weight += np.log(evidence).sum(axis=(1, 2))
            posterior = np.where(struck, down, down * bad / evidence)
        failed = self.rng.random(posterior.shape) < np.nan_to_num(posterior)
        # Uniforms that make the shared dynamics produce exactly the sampled failures.
        forced = np.where((w.state.failed > 0) == failed, F32(2), F32(-1))
        state = step(
            system, w.state, effects, forced, hazard_scale=hazard_scale, edge_scale=edge_scale
        )
        w.state = knock_out(system, state, struck)
        self.t += 1
        self._path.append(w.state.failed[:, 0, :])
        self._effects.append(effects)
        weight = self._weights()
        if 1 / float((weight**2).sum()) < len(w) / 2:
            self._collapse()

    def _weights(self) -> np.ndarray:
        shifted = self._log_weight - self._log_weight.max()
        weight: np.ndarray = np.exp(shifted)
        return weight / weight.sum()

    def _resample(self, log_weight: np.ndarray, size: int) -> np.ndarray:
        if not np.isfinite(log_weight.max()):
            raise RuntimeError("no hypothesis explains the readings")
        weight = np.exp(log_weight - log_weight.max())
        points = (np.arange(size) + self.rng.random()) / size
        cdf = np.cumsum(weight / weight.sum())
        return np.minimum(np.searchsorted(cdf, points), len(weight) - 1)

    def _collapse(self) -> None:
        index = self._resample(self._log_weight, len(self.worlds))
        self.worlds = self.worlds.take(index)
        self._pick = self._pick[index]
        self._path = [failed[index] for failed in self._path]
        self._log_weight = np.zeros(len(index))

    def _path_likelihood(self, hazard: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Log-likelihood of each node's history of failures, (w, n), given its parameters."""
        system = replace(self.estimate, hazard=hazard, edge_hazard=edges)
        total = np.zeros(self._pick.shape)
        for t, effects in enumerate(self._effects):
            before, after = self._path[t][:, None, :], self._path[t + 1]
            hazard_scale, edge_scale = self.worlds.scales(t)
            p = failure_probability(
                system, before, effects, hazard_scale=hazard_scale, edge_scale=edge_scale
            )[:, 0, :].clip(1e-9, 1 - 1e-7)
            informative = (before[:, 0, :] == 0) & ~self.worlds.struck(t)[:, 0, :]
            total += np.where(informative, np.where(after > 0, np.log(p), np.log1p(-p)), 0)
        return total

    def refresh(self) -> None:
        """Give every world new parameters without changing the distribution they represent.

        Candidates come from the posterior given the estimate, so a node accepts them on the
        likelihood of its own history. The service curve is then replayed.
        """
        self._collapse()
        w = self.worlds
        current = self._path_likelihood(w.hazard, w.edge_hazard)
        for _ in range(MOVES):
            pick = self.rng.integers(POOL, size=self._pick.shape)
            hazard, edges, _dependency = self._parameters(pick)
            new = self._path_likelihood(hazard, edges)
            accept = np.log(self.rng.random(new.shape)) < new - current
            self._pick = np.where(accept, pick, self._pick)
            current = np.where(accept, new, current)
        w.hazard, w.edge_hazard, w.dependency = self._parameters(self._pick)
        system = w.system(self.estimate)
        state = State.initial(self.estimate, self._path[0][:, None, :])
        for t, effects in enumerate(self._effects):
            after = self._path[t + 1][:, None, :] > 0
            forced = np.where((state.failed > 0) == after, F32(2), F32(-1))
            state = knock_out(system, step(system, state, effects, forced), w.struck(t))
        w.state = state

    def failure_probability(self) -> np.ndarray:
        """Posterior probability that each node is failed now."""
        marginal: np.ndarray = self._weights() @ self.worlds.state.failed[:, 0, :]
        return marginal

    def sample(self, size: int) -> Worlds:
        """Equally weighted worlds, in random order."""
        index = self._resample(self._log_weight, size)
        return self.worlds.take(self.rng.permutation(index))


class PosteriorSimulator(PlanSimulator):
    """Same interface as the planner's simulator, with posterior worlds behind it.

    ``worlds`` holds one batch per channel, so a plan can be chosen on one batch and judged on
    another. As in the planner's simulator, no action is taken after the plan.
    """

    def __init__(
        self,
        system: CompiledSystem,
        worlds: dict[str, Worlds],
        persistent: Persistent,
        *,
        start: int,
        steps: int,
        epoch_len: int,
        total_budget: float,
        weights: ObjectiveWeights,
        seed: int,
    ) -> None:
        super().__init__(
            system,
            np.zeros(system.n, F32),
            persistent,
            horizon=steps - start,
            outcome_share=(steps - start) / steps,
            epoch_len=epoch_len,
            total_budget=total_budget,
            weights=weights,
            parameter_sigma=0.0,
            seed=seed,
        )
        self.worlds, self.start = worlds, start

    def _rollout(
        self, plans: Sequence[Sequence[Action]], n_sims: int, channel: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        full = self.worlds[channel]
        if n_sims > len(full):
            raise ValueError(f"channel {channel!r} holds {len(full)} worlds, {n_sims} asked")
        w = full.take(np.arange(n_sims))
        system, c, n = w.system(self.system), len(plans), self.system.n
        uniforms = stream(self.seed, "judge", channel, self.start).random(
            (self.horizon, len(full), 1, n), F32
        )[:, :n_sims]
        effects = PlanEffects(self.system, plans, self.persistent, self.epoch_len)
        shape = (n_sims, c, n)
        state = State(*(np.broadcast_to(x, shape) for x in vars(w.state).values()))
        risk = np.empty((self.horizon, c, n_sims), F32)
        service = np.empty_like(risk)
        node = np.zeros((c, n))
        for t in range(self.horizon):
            hazard_scale, edge_scale = w.scales(self.start + t)
            state = step(
                system,
                state,
                effects.at(t),
                uniforms[t],
                hazard_scale=hazard_scale,
                edge_scale=edge_scale,
            )
            state = knock_out(system, state, w.struck(self.start + t))
            risk[t] = (state.failed @ system.weight).T
            service[t] = (state.service @ system.weight).T
            node += state.failed.mean(axis=0)
        self.rollouts += c * n_sims
        return risk, service, node / self.horizon
