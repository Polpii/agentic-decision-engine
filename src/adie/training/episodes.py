"""Missions played step by step, with the posterior over hidden worlds alongside."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from adie.core.interventions import Action
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import Mission, MissionConfig
from adie.strategies.base import DecisionContext
from adie.training.posterior import PosteriorFilter, PosteriorSimulator

#: Worlds in each batch. Plans are searched on one batch and judged on the other.
SEARCH_WORLDS = 192
JUDGE_WORLDS = 512

Behaviour = Callable[["Moment"], list[Action]]


@dataclass
class Moment:
    """One decision: what the decision maker sees, and the worlds that could be behind it."""

    mission: Mission
    context: DecisionContext
    posterior: PosteriorFilter
    simulator: PosteriorSimulator

    def informed(self) -> DecisionContext:
        """The same decision, with plans simulated on posterior worlds."""
        return replace(self.context, simulator=self.simulator)


def play(config: MissionConfig, behaviour: Behaviour, particles: int = 2048) -> Iterator[Moment]:
    """Yield every decision of a mission, then execute what ``behaviour`` chooses."""
    mission = Mission(config.model_copy(update={"auto_approve": True}))
    world = mission.world
    posterior = PosteriorFilter(
        ENVIRONMENTS[config.environment],
        mission.graph,
        mission.estimate,
        world.sensors,
        steps=config.steps,
        seed=config.seed,
        particles=particles,
    )
    mission._sense(first=True)
    posterior.begin(mission.reading)
    while world.t < config.steps:
        context = mission.context = mission.build_context()
        posterior.refresh()
        simulator = PosteriorSimulator(
            mission.estimate,
            # "plan" serves the optimisers, which ask for at most SEARCH_WORLDS futures.
            {"plan": posterior.sample(SEARCH_WORLDS), "judge": posterior.sample(JUDGE_WORLDS)},
            world.persistent,
            start=world.t,
            steps=config.steps,
            epoch_len=config.epoch_len,
            total_budget=config.constraints.total_budget,
            weights=config.weights,
            seed=config.seed,
        )
        moment = Moment(mission, context, posterior, simulator)
        yield moment
        plan, _ = mission.gate(behaviour(moment))
        mission.spent += context.cost(plan)
        mission._counts["actions"] += len(plan)
        world.intervene(plan)
        for _ in range(min(config.epoch_len, config.steps - world.t)):
            effects = world.current_effects()
            mission.filter.predict(effects)
            world.advance()
            mission._sense()
            posterior.advance(effects, mission.reading, world.inspected)
        mission.epoch += 1
    mission._latencies.append(0.0)
    mission.finish()
