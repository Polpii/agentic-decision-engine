"""The hidden world, its noisy sensors, and the decision maker's belief filter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from adie.core.dynamics import State, failure_probability, step
from adie.core.interventions import Action, ActionType, Effects, Persistent, PlanEffects
from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem, SystemGraph
from adie.core.rng import stream


class Shock(BaseModel):
    """A change in the environment that decision makers are not told about."""

    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0)
    label: str
    targets: list[str] = Field(default_factory=list)
    hazard_scale: float = 1.0
    edge_scale: float = 1.0


@dataclass(frozen=True)
class SensorModel:
    """Observation quality as a function of one ``uncertainty`` knob in [0, 1]."""

    false_negative: float
    false_positive: float
    dropout: float
    blind: float  # chance a node's sensor is dark for a whole decision epoch
    parameter_sigma: float  # log-normal error of estimated hazards and propagation
    hidden_edges: float  # share of dependencies missing from the estimated graph

    @classmethod
    def from_uncertainty(cls, u: float) -> SensorModel:
        return cls(0.25 * u, 0.08 * u, 0.3 * u, 0.5 * u, 0.6 * u, 0.15 * u)


def estimated_system(
    graph: SystemGraph, truth: CompiledSystem, sensors: SensorModel, seed: int
) -> tuple[CompiledSystem, list[tuple[str, str]]]:
    """The decision maker's imperfect copy of the system, and the edges it does not know."""
    rng = stream(seed, "estimate")
    sigma = sensors.parameter_sigma
    hidden = [e for e in graph.edges if rng.random() < sensors.hidden_edges]
    mask = np.ones((truth.n, truth.n), F32)
    for e in hidden:
        mask[truth.index[e.source], truth.index[e.target]] = 0

    def noisy(x: np.ndarray) -> np.ndarray:
        return (x * np.exp(sigma * rng.standard_normal(x.shape))).astype(F32)

    estimate = replace(
        truth,
        edge_hazard=noisy(truth.edge_hazard) * mask,
        dependency=np.clip(noisy(truth.dependency) * mask, 0, 0.95),
        hazard=noisy(truth.hazard),
    )
    return estimate, [(e.source, e.target) for e in hidden]


class World:
    """Ground truth for one episode.

    Randomness is drawn up front, so every strategy that plays the same seed faces the same
    luck and differs only through its interventions.
    """

    def __init__(
        self,
        graph: SystemGraph,
        *,
        initial_failures: Sequence[str],
        shocks: Sequence[Shock],
        steps: int,
        epoch_len: int,
        uncertainty: float,
        seed: int,
        mechanism: Mechanism | None = None,
    ) -> None:
        self.system = graph.compile()
        self.mechanism = mechanism
        self._strikes = stream(seed, "strikes")
        self.sensors = SensorModel.from_uncertainty(uncertainty)
        self.epoch_len = epoch_len
        self.shocks = sorted(shocks, key=lambda s: s.step)
        n = self.system.n
        self._uniforms = stream(seed, "world").random((steps, n), F32)
        obs = stream(seed, "sensors")
        self._noise = obs.random((steps + 1, n), F32)
        self._dropout = obs.random((steps + 1, n), F32)
        self._blind = obs.random((steps // epoch_len + 2, n), F32) < self.sensors.blind
        failed = np.zeros(n, F32)
        for node_id in initial_failures:
            failed[self.system.index[node_id]] = 1
        self.state = State.initial(self.system, failed)
        self.t = 0
        self.persistent = Persistent.none(n)
        self.hazard_scale = self.edge_scale = 1.0
        self.inspected = np.zeros(n, bool)
        self._effects = PlanEffects(self.system, [[]], self.persistent, epoch_len)
        self._decided_at = 0

    def intervene(self, actions: Sequence[Action]) -> None:
        self._effects = PlanEffects(self.system, [list(actions)], self.persistent, self.epoch_len)
        self.persistent = self.persistent.apply(self.system, actions)
        self._decided_at = self.t
        self.inspected = np.zeros(self.system.n, bool)
        for a in actions:
            if a.type is ActionType.INSPECT:
                self.inspected[self.system.index[a.target]] = True

    def current_effects(self) -> Effects:
        return self._effects.at(self.t - self._decided_at).reshape(0)

    def advance(self) -> list[Shock]:
        """Advance one step and return the shocks that struck during it."""
        struck = [s for s in self.shocks if s.step == self.t]
        for s in struck:
            self.hazard_scale *= s.hazard_scale
            self.edge_scale *= s.edge_scale
        effects, extra = self.current_effects(), None
        if self.mechanism:
            struck_groups = self.mechanism.strikes(self._strikes.random(self.mechanism.groups))
            extra = self.mechanism.hazard(self.state.failed, effects, struck_groups)
        self.state = step(
            self.system,
            self.state,
            effects,
            self._uniforms[self.t],
            hazard_scale=self.hazard_scale,
            edge_scale=self.edge_scale,
            extra=extra,
        )
        for s in struck:
            for target in s.targets:
                i = self.system.index[target]
                self.state.failed[i] = 1
                self.state.service[i] = min(self.state.service[i], self.system.failed_service[i])
        if self.mechanism:
            share = self.mechanism.served(self.state.failed, effects)
            if share is not None:
                self.state.service = (self.state.service * share).astype(F32)
        self.t += 1
        return struck

    def observe(self) -> np.ndarray:
        """Sensor reading per node: 1 failed, 0 healthy, -1 no data."""
        truth = self.state.failed > 0
        noise = self._noise[self.t]
        reading = np.where(
            truth, noise >= self.sensors.false_negative, noise < self.sensors.false_positive
        ).astype(np.int8)
        dark = self._blind[self.t // self.epoch_len] | (
            self._dropout[self.t] < self.sensors.dropout
        )
        reading[dark] = -1
        return np.where(self.inspected, truth, reading).astype(np.int8)


class BeliefFilter:
    """Mean-field Bayesian filter over node failures, using only the estimated system."""

    def __init__(self, system: CompiledSystem, sensors: SensorModel, prior: float = 0.05) -> None:
        self.system, self.sensors = system, sensors
        self.p = np.full(system.n, prior, F32)
        self.mechanism: Mechanism | None = None

    def predict(self, effects: Effects) -> None:
        extra = self.mechanism.expected(self.p, effects) if self.mechanism else None
        p_fail = failure_probability(self.system, self.p, effects, extra=extra)
        p_recover = np.minimum(self.system.recovery + effects.recovery, 0.95)
        self.p = (self.p * (1 - p_recover) + (1 - self.p) * p_fail).astype(F32)

    def update(self, reading: np.ndarray, exact: np.ndarray) -> None:
        # Floors keep a surprising but possible reading from dividing by zero.
        fn = np.maximum(np.where(exact, 0.0, self.sensors.false_negative), 1e-4)
        fp = np.maximum(np.where(exact, 0.0, self.sensors.false_positive), 1e-4)
        like_failed = np.where(reading == 1, 1 - fn, fn)
        like_ok = np.where(reading == 1, fp, 1 - fp)
        posterior = self.p * like_failed / (self.p * like_failed + (1 - self.p) * like_ok)
        self.p = np.where(reading < 0, self.p, posterior).astype(F32)
