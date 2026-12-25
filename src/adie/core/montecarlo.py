"""Batched Monte Carlo evaluation of intervention plans under belief and model uncertainty."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from adie.core.dynamics import State, step
from adie.core.interventions import Action, Persistent, PlanEffects, plan_cost, plan_key
from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem
from adie.core.objective import ObjectiveWeights, cvar
from adie.core.rng import stream

#: Independent parameter draws per evaluation. Rollouts are split evenly between them.
ENSEMBLE = 4

#: Rollouts simulated at once. Arrays of this size stay in the processor cache, which makes
#: evaluation about twice as fast as large batches. The results are the same.
CHUNK_ROLLOUTS = 1536


@dataclass(frozen=True)
class PlanEvaluation:
    actions: tuple[Action, ...]
    cost: float
    n_sims: int
    risk: float  # expected criticality-weighted failed share, averaged over the horizon
    availability: float  # expected criticality-weighted service
    loss_mean: float
    loss_cvar: float
    objective: float
    samples: np.ndarray = field(repr=False, compare=False)

    @property
    def stderr(self) -> float:
        """Standard error of ``loss_mean``."""
        return float(self.samples.std(ddof=1) / np.sqrt(self.n_sims))

    def paired_stderr(self, other: PlanEvaluation) -> float:
        """Standard error of the mean loss difference; valid when both share a channel."""
        return float((self.samples - other.samples).std(ddof=1) / np.sqrt(self.n_sims))

    def summary(self) -> dict[str, object]:
        return {
            "actions": [a.key for a in self.actions],
            "cost": round(self.cost, 3),
            "n_sims": self.n_sims,
            "risk": round(self.risk, 4),
            "availability": round(self.availability, 4),
            "loss_cvar90": round(self.loss_cvar, 4),
            "objective": round(self.objective, 4),
            "stderr": round(self.stderr, 4),
        }


@dataclass(frozen=True)
class Forecast:
    availability_mean: list[float]
    availability_p10: list[float]
    availability_p90: list[float]
    risk_mean: list[float]
    node_failure: np.ndarray  # probability of being failed, averaged over the horizon


class PlanSimulator:
    """Evaluates plans with the decision maker's *estimated* system and belief.

    All plans evaluated on the same ``channel`` see identical random numbers.

    ``outcome_share`` is the share of the mission covered by the horizon. Outcomes are scaled
    by it so that an objective is in the same unit as the mission loss. Without it, a benefit
    that lasts half a mission would be weighed against cost as if it lasted all of it.
    """

    def __init__(
        self,
        system: CompiledSystem,
        belief: np.ndarray,
        persistent: Persistent,
        *,
        horizon: int,
        outcome_share: float,
        epoch_len: int,
        total_budget: float,
        weights: ObjectiveWeights,
        parameter_sigma: float,
        seed: int,
        hazard_scale: float = 1.0,
        edge_scale: float = 1.0,
        mechanism: Mechanism | None = None,
    ) -> None:
        self.system = system
        self.belief = belief.astype(F32)
        self.persistent = persistent
        self.horizon = horizon
        self.outcome_share = outcome_share
        self.epoch_len = epoch_len
        self.total_budget = total_budget
        self.weights = weights
        self.parameter_sigma = parameter_sigma
        self.seed = seed
        self.hazard_scale = hazard_scale
        self.edge_scale = edge_scale
        self.mechanism = mechanism
        self.rollouts = 0
        self._cache: dict[tuple[tuple[str, ...], int, str], PlanEvaluation] = {}
        self._noise: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def evaluate(
        self, plans: Sequence[Sequence[Action]], n_sims: int = 128, channel: str = "plan"
    ) -> list[PlanEvaluation]:
        n_sims = max(ENSEMBLE, n_sims - n_sims % ENSEMBLE)
        missing: dict[tuple[str, ...], Sequence[Action]] = {}
        for plan in plans:
            key = plan_key(plan)
            if (key, n_sims, channel) not in self._cache:
                missing.setdefault(key, plan)
        batch = list(missing.values())
        chunk = max(1, CHUNK_ROLLOUTS // n_sims)
        for start in range(0, len(batch), chunk):
            for result in self._run(batch[start : start + chunk], n_sims, channel):
                self._cache[(plan_key(result.actions), n_sims, channel)] = result
        return [self._cache[(plan_key(p), n_sims, channel)] for p in plans]

    def _draws(self, n_sims: int, channel: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (n_sims, channel) not in self._noise:
            rng = stream(self.seed, "planner", channel, n_sims)
            n, per = self.system.n, n_sims // ENSEMBLE
            start = rng.random((ENSEMBLE, 1, per, n), F32)
            uniforms = rng.random((self.horizon, ENSEMBLE, 1, per, n), F32)
            sigma = F32(self.parameter_sigma)
            normal = rng.standard_normal((ENSEMBLE, 1, n, n), F32)
            edges = self.system.edge_hazard * np.exp(sigma * normal - sigma**2 / 2)
            self._noise[(n_sims, channel)] = (start, uniforms, edges)
        return self._noise[(n_sims, channel)]

    def _rollout(
        self, plans: Sequence[Sequence[Action]], n_sims: int, channel: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-step failed share and service ``(T, plan, sim)``, and node failures."""
        system, c, n = self.system, len(plans), self.system.n
        start, uniforms, edges = self._draws(n_sims, channel)
        effects = PlanEffects(system, plans, self.persistent, self.epoch_len)
        failed = np.broadcast_to(start < self.belief, (ENSEMBLE, c, n_sims // ENSEMBLE, n))
        state = State.initial(system, failed)
        risk = np.empty((self.horizon, c, n_sims), F32)
        service = np.empty_like(risk)
        node = np.zeros((c, n))

        def per_sim(x: np.ndarray) -> np.ndarray:
            return (x @ system.weight).swapaxes(0, 1).reshape(c, n_sims)

        lift = (None, slice(None), None, slice(None))  # (plan, n) -> (ensemble, plan, sim, n)
        strikes = None
        if self.mechanism:
            shape = (self.horizon, ENSEMBLE, 1, n_sims // ENSEMBLE, self.mechanism.groups)
            draws = stream(self.seed, "strikes", channel, n_sims).random(shape, F32)
            strikes = self.mechanism.strikes(draws)
        for t in range(self.horizon):
            now, extra = effects.at(t).reshape(lift), None
            if self.mechanism and strikes is not None:
                extra = self.mechanism.hazard(state.failed, now, strikes[t])
            state = step(
                system,
                state,
                now,
                uniforms[t],
                edge_hazard=edges,
                hazard_scale=self.hazard_scale,
                edge_scale=self.edge_scale,
                extra=extra,
            )
            if self.mechanism:
                share = self.mechanism.served(state.failed, now)
                if share is not None:
                    state.service = (state.service * share).astype(F32)
            risk[t], service[t] = per_sim(state.failed), per_sim(state.service)
            node += state.failed.mean(axis=(0, 2))
        self.rollouts += c * n_sims
        return risk, service, node / self.horizon

    def _run(
        self, plans: Sequence[Sequence[Action]], n_sims: int, channel: str
    ) -> list[PlanEvaluation]:
        risk, service, _ = self._rollout(plans, n_sims, channel)
        w = self.weights
        risk_mean, service_mean = risk.mean(axis=0), service.mean(axis=0)
        out = []
        for k, plan in enumerate(plans):
            cost = plan_cost(self.system, plan)
            spent = w.cost * cost / max(self.total_budget, 1e-9)
            outcome = w.risk * risk_mean[k] + w.service * (1 - service_mean[k])
            loss = outcome * F32(self.outcome_share) + F32(spent)
            mean, tail = float(loss.mean()), cvar(loss)
            out.append(
                PlanEvaluation(
                    actions=tuple(plan),
                    cost=cost,
                    n_sims=n_sims,
                    risk=float(risk_mean[k].mean()),
                    availability=float(service_mean[k].mean()),
                    loss_mean=mean,
                    loss_cvar=tail,
                    objective=(1 - w.tail) * mean + w.tail * tail,
                    samples=loss,
                )
            )
        return out

    def forecast(self, plan: Sequence[Action], n_sims: int = 256) -> Forecast:
        risk, service, node = self._rollout([plan], n_sims, "forecast")
        low, high = np.percentile(service[:, 0], [10, 90], axis=1)
        return Forecast(
            availability_mean=_rounded(service[:, 0].mean(axis=1)),
            availability_p10=_rounded(low),
            availability_p90=_rounded(high),
            risk_mean=_rounded(risk[:, 0].mean(axis=1)),
            node_failure=node[0],
        )


def _rounded(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in x]
