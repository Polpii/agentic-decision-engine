"""What every decision strategy receives and returns."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field

from adie.core.interventions import Action, ActionType, action_cost, plan_cost
from adie.core.model import CompiledSystem, SystemGraph
from adie.core.montecarlo import PlanEvaluation, PlanSimulator
from adie.policy.engine import Constraints, PolicyEngine, Verdict

Emit = Callable[..., None]

#: Rollouts behind the evidence shown to the policy engine.
EVIDENCE_SIMS = 256


class Usage(BaseModel):
    """Measured language model usage. Stays at zero when no model is called."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: Usage) -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd


class Decision(BaseModel):
    actions: list[Action]
    rationale: str
    usage: Usage = Field(default_factory=Usage)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


@dataclass
class DecisionContext:
    """Everything a strategy may look at. It holds estimates only, never ground truth."""

    graph: SystemGraph
    system: CompiledSystem
    belief: np.ndarray
    reading: np.ndarray
    simulator: PlanSimulator
    policy: PolicyEngine
    constraints: Constraints
    allowance: float
    remaining_budget: float
    step: int
    epoch: int
    epochs_left: int
    seed: int
    action_names: dict[str, str]
    failed_term: str
    emit: Emit
    _forbidden: set[str] | None = field(default=None, repr=False)

    def check(self, plan: Sequence[Action], channel: str = "evidence") -> Verdict:
        """Validate a plan against policy, with simulation evidence on its own channel."""
        evaluation = baseline = None
        if all(a.target in self.system.index for a in plan):
            evaluation, baseline = self.simulator.evaluate([plan, []], EVIDENCE_SIMS, channel)
        return self.policy.check(
            plan,
            graph=self.graph,
            system=self.system,
            constraints=self.constraints,
            allowance=self.allowance,
            belief=self.belief.tolist(),
            evaluation=evaluation,
            baseline=baseline,
        )

    def cost(self, plan: Sequence[Action]) -> float:
        return plan_cost(self.system, plan)

    def candidates(self, nodes: Sequence[str] | None = None) -> list[Action]:
        """Single actions that are affordable, permitted and not already in force."""
        if self._forbidden is None:
            self._forbidden = self.policy.forbidden_actions(
                self.graph, self.system, self.belief.tolist()
            )
        persistent = self.simulator.persistent
        has_upstream = self.system.dependency.sum(axis=0) > 0
        out = []
        for node_id in nodes if nodes is not None else self.system.ids:
            i = self.system.index[node_id]
            for kind in ActionType:
                action = Action(type=kind, target=node_id)
                if (
                    kind is ActionType.INSPECT
                    or (kind is ActionType.HARDEN and persistent.hazard[i] < 1)
                    or (
                        kind is ActionType.BACKUP
                        and (persistent.dependency[i] < 1 or not has_upstream[i])
                    )
                    or action.key in self._forbidden
                    or action_cost(self.system, action) > self.allowance
                ):
                    continue
                out.append(action)
        return out

    def fits(self, plan: Sequence[Action]) -> bool:
        """Cheap plan-level feasibility, without simulation evidence."""
        return self.policy.check(
            plan,
            graph=self.graph,
            system=self.system,
            constraints=self.constraints,
            allowance=self.allowance,
            belief=self.belief.tolist(),
            evaluation=None,
            baseline=None,
        ).allowed


class Strategy(Protocol):
    key: str
    title: str
    family: str  # "baseline", "classical", "agentic", "hybrid" or "reference"
    summary: str

    def decide(self, ctx: DecisionContext) -> Decision: ...


def describe(ctx: DecisionContext, best: PlanEvaluation, baseline: PlanEvaluation) -> str:
    """One factual sentence on what simulation predicts for a plan."""
    if not best.actions:
        return "No affordable intervention improves the simulated outcome, so none is proposed."
    return (
        f"Over {best.n_sims} simulated futures, the plan changes expected failed criticality "
        f"from {baseline.risk:.1%} to {best.risk:.1%} and availability from "
        f"{baseline.availability:.1%} to {best.availability:.1%}, at a cost of {best.cost:.1f}."
    )
