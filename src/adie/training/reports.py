"""Fact sheets for incident reports, and what reading a report is worth.

A sheet says what the author of a report knows. Somebody else turns it into text, and a reader
turns the text back into claims. Claims enter the belief filter as dated evidence. They are scored
by the plan they lead to, on the true state of the system, over many possible futures.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from adie.core.dynamics import State
from adie.core.interventions import Action, Effects
from adie.core.model import F32
from adie.core.rng import stream
from adie.core.world import BeliefFilter
from adie.runtime.mission import Mission, MissionConfig
from adie.strategies.base import DecisionContext
from adie.strategies.classical import greedy_plan
from adie.training.posterior import PosteriorSimulator, Worlds

#: Seeds of fact sheets. Nothing else uses them.
SPLITS = {"development": (40_000, 1_000), "judge": (50_000, 1_000)}

#: How often an author is wrong, by basis.
AUTHOR_ERROR = {"seen": 0.05, "hearsay": 0.25}
#: How far back a report looks, in steps.
MEMORY = 8
FUTURES = 512

Basis = Literal["seen", "hearsay"]


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str = ""
    source: str = ""
    node: str
    status: Literal["failed", "healthy"]
    step: int | None = Field(default=None, ge=0, description="When it was true, if known.")
    basis: Basis = "seen"


@dataclass
class Point:
    """One decision of a mission, with the history needed to insert evidence into the past."""

    mission: Mission
    context: DecisionContext
    first_reading: np.ndarray
    history: list[tuple[Effects, np.ndarray, np.ndarray]]
    path: list[np.ndarray] = field(repr=False)  # true failures at every step so far

    def belief(self, claims: Iterable[Claim], error: dict[str, float] = AUTHOR_ERROR) -> np.ndarray:
        """Replay the filter with each claim inserted at the step it refers to.

        An undated claim is taken as current. A source is counted once per node and step, and
        its last word replaces what it said before.
        """
        now = len(self.history)
        index = self.context.system.index
        latest: dict[tuple[str, str, int], Claim] = {}
        for c in claims:
            step = now if c.step is None else c.step
            if c.node in index and step <= now:
                latest[(c.source, c.node, step)] = c
        at: dict[int, list[Claim]] = {}
        for (_, _, step), c in latest.items():
            at.setdefault(step, []).append(c)

        belief = BeliefFilter(self.context.system, self.mission.world.sensors)

        def insert(step: int) -> None:
            for c in at.get(step, []):
                i, e = index[c.node], error[c.basis]
                failed, healthy = (1 - e, e) if c.status == "failed" else (e, 1 - e)
                p = float(belief.p[i])
                belief.p[i] = p * failed / (p * failed + (1 - p) * healthy)

        belief.update(self.first_reading, np.zeros(len(index), bool))
        insert(0)
        for t, (effects, reading, exact) in enumerate(self.history, 1):
            belief.predict(effects)
            belief.update(reading, exact)
            insert(t)
        return belief.p

    def plan(self, belief: np.ndarray) -> list[Action]:
        """What greedy Monte Carlo decides with this belief, after the policy gate."""
        usual = self.mission.filter.p
        self.mission.filter.p = belief
        try:
            context = self.mission.context = self.mission.build_context()
            plan, _ = self.mission.gate(list(greedy_plan(context).actions))
            return plan
        finally:
            self.mission.filter.p = usual
            self.mission.context = self.context

    def losses(self, plans: list[list[Action]]) -> np.ndarray:
        """Expected loss of each plan given the true state, over the same random futures."""
        world, config = self.mission.world, self.mission.config
        target = np.zeros((1, len(world.shocks), world.system.n), bool)
        for k, shock in enumerate(world.shocks):
            target[0, k, [world.system.index[i] for i in shock.targets]] = True
        state = world.state
        truth = Worlds(
            hazard=world.system.hazard[None, None],
            edge_hazard=world.system.edge_hazard[None],
            dependency=world.system.dependency[None],
            shock_step=np.array([[s.step for s in world.shocks]]),
            shock_target=target,
            hazard_factor=np.array([s.hazard_scale for s in world.shocks]),
            edge_factor=np.array([s.edge_scale for s in world.shocks]),
            state=State(*(x[None, None].astype(F32) for x in vars(state).values())),
        ).take(np.zeros(FUTURES, int))
        simulator = PosteriorSimulator(
            world.system,
            {"judge": truth},
            world.persistent,
            start=world.t,
            steps=config.steps,
            epoch_len=config.epoch_len,
            total_budget=config.constraints.total_budget,
            weights=config.weights,
            seed=config.seed,
        )
        return np.array([e.loss_mean for e in simulator.evaluate(plans, FUTURES, "judge")])


def decisions(config: MissionConfig) -> Iterator[Point]:
    """Every decision of a greedy mission that receives no report.

    The states do not depend on the reader, so all readers face the same texts.
    """
    mission = Mission(config.model_copy(update={"auto_approve": True, "strategy": "greedy_mc"}))
    world = mission.world
    mission._sense(first=True)
    first = mission.reading.copy()
    path = [world.state.failed.copy()]
    history: list[tuple[Effects, np.ndarray, np.ndarray]] = []
    while world.t < config.steps:
        mission.context = mission.build_context()
        yield Point(mission, mission.context, first, list(history), list(path))
        plan, _ = mission.gate(list(greedy_plan(mission.context).actions))
        mission.spent += mission.context.cost(plan)
        world.intervene(plan)
        for _ in range(min(config.epoch_len, config.steps - world.t)):
            effects = world.current_effects()
            mission.filter.predict(effects)
            world.advance()
            mission._sense()
            history.append((effects, mission.reading.copy(), world.inspected.copy()))
            path.append(world.state.failed.copy())
        mission.epoch += 1


def sheets(point: Point, split: str) -> list[dict[str, Any]]:
    """One to three reports available at a decision. ``author_wrong`` is not for the writer."""
    config, ids = point.mission.config, point.context.system.ids
    first, count = SPLITS[split]
    if not first <= config.seed < first + count:
        raise ValueError(f"seed {config.seed} does not belong to the {split} split")
    now = point.context.step
    labels = ("sheet", config.environment, round(config.uncertainty * 100))
    start_hour = int(stream(config.seed, *labels).integers(24))
    rng = stream(config.seed, *labels, now)
    key = f"{config.environment}-{config.uncertainty}-{config.seed}-{now}"
    names = {n.id: n.name for n in point.context.graph.nodes}
    out: list[dict[str, Any]] = []

    def fact(node: int, step: int, dated: bool, basis: Basis) -> dict[str, Any]:
        wrong = bool(rng.random() < AUTHOR_ERROR[basis])
        failed = bool(point.path[step][node] > 0) != wrong
        return {
            "node": ids[node],
            "status": "failed" if failed else "healthy",
            "step": step if dated else None,
            "basis": basis,
            "author_wrong": wrong,
        }

    for k in range(int(rng.integers(1, 4))):
        if out and out[-1]["facts"] and rng.random() < 0.1:
            # The same person writes again and adds nothing new.
            out.append({**out[-1], "report_id": f"{key}-r{k + 1}", "repeats": True})
            continue
        # People write about failures more often than about what works.
        weight = 1.0 + 4 * point.path[now]
        order = rng.choice(len(ids), len(ids), replace=False, p=weight / weight.sum())
        n_facts = 0 if rng.random() < 0.1 else int(rng.integers(1, 5))
        facts: list[dict[str, Any]] = []
        for node in order[:n_facts].tolist():
            basis: Basis = "seen" if rng.random() < 0.7 else "hearsay"
            step = int(rng.integers(max(0, now - MEMORY), now + 1))
            changes = [
                s
                for s in range(max(1, now - MEMORY), now + 1)
                if point.path[s][node] != point.path[s - 1][node]
            ]
            draw = rng.random()
            if changes and draw < 0.4:  # "was down until ten"
                change = changes[-1]
                facts += [fact(node, change - 1, True, basis), fact(node, change, True, basis)]
            elif draw < 0.7:
                facts.append(fact(node, now, True, basis))
            else:  # older news, with or without a time
                facts.append(fact(node, step, draw < 0.9, basis))
        corrected = None
        if facts and rng.random() < 0.1:
            # The author first said the opposite of the first fact, and takes it back.
            opposite = "healthy" if facts[0]["status"] == "failed" else "failed"
            corrected = {**facts[0], "status": opposite, "author_wrong": None}
        out.append(
            {
                "report_id": f"{key}-r{k + 1}",
                "split": split,
                "environment": config.environment,
                "uncertainty": config.uncertainty,
                "seed": config.seed,
                "source": f"person-{k + 1}",
                "written_at_step": now,
                "clock": {"hour_of_step_0": start_hour, "hours_per_step": 1},
                "failed_means": point.context.failed_term,
                "facts": facts,
                "retracted_first": corrected,
                "mentioned_without_state": [
                    ids[i] for i in order[n_facts : n_facts + int(rng.integers(3))]
                ],
                "repeats": False,
                "nodes": names,
            }
        )
    return out


def true_claims(reports: list[dict[str, Any]]) -> list[Claim]:
    """What a perfect reader extracts. The mistakes of the authors are still in there."""
    return [
        Claim(
            report_id=r["report_id"],
            source=r["source"],
            **{k: f[k] for k in ("node", "status", "step", "basis")},
        )
        for r in reports
        for f in r["facts"]
    ]
