"""Deterministic policy validation of intervention plans.

No language model takes part here. A plan executes only if this engine returns a verdict
without any ``deny`` finding, whatever strategy proposed it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from importlib import resources
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from adie.core.interventions import Action, ActionType, action_cost, plan_cost
from adie.core.model import CompiledSystem, SystemGraph
from adie.core.montecarlo import PlanEvaluation
from adie.policy.expressions import Expression, PolicyExpressionError

Effect = Literal["deny", "require_approval", "warn"]


class Constraints(BaseModel):
    """Limits chosen by the operator for one mission."""

    model_config = ConfigDict(extra="forbid")

    total_budget: float = Field(default=40.0, gt=0, le=10_000)
    max_actions: int = Field(default=5, ge=1, le=20, description="Per decision.")
    max_isolations: int = Field(default=3, ge=0, le=20, description="Per decision.")
    max_availability_sacrifice: float = Field(
        default=0.08,
        ge=0,
        le=1,
        description="Largest predicted drop in availability, relative to doing nothing.",
    )


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    scope: Literal["plan", "action"]
    effect: Effect
    when: str


class Finding(BaseModel):
    rule: str
    effect: Effect
    description: str
    action: str | None = None


class Verdict(BaseModel):
    allowed: bool
    requires_approval: bool
    findings: list[Finding]
    rules_checked: int

    @property
    def denials(self) -> list[Finding]:
        return [f for f in self.findings if f.effect == "deny"]


class PolicyEngine:
    def __init__(self, rules: Sequence[Rule]) -> None:
        duplicated = [k for k, v in Counter(r.id for r in rules).items() if v > 1]
        if duplicated:
            raise ValueError(f"duplicate rule ids: {duplicated}")
        self.rules = list(rules)
        self._compiled = [(rule, Expression(rule.when)) for rule in rules]

    @classmethod
    def for_domain(cls, domain: str) -> PolicyEngine:
        """Base rules plus the domain overlay, if one exists."""
        folder = resources.files("adie.policy") / "rules"
        rules: list[Rule] = []
        for name in ("base", domain):
            path = folder / f"{name}.yaml"
            if path.is_file():
                rules += [Rule(**r) for r in yaml.safe_load(path.read_text("utf-8"))["rules"]]
        return cls(rules)

    def check(
        self,
        plan: Sequence[Action],
        *,
        graph: SystemGraph,
        system: CompiledSystem,
        constraints: Constraints,
        allowance: float,
        belief: Sequence[float],
        evaluation: PlanEvaluation | None,
        baseline: PlanEvaluation | None,
    ) -> Verdict:
        unknown = [a for a in plan if a.target not in system.index]
        if unknown:
            findings = [
                Finding(
                    rule="known-target",
                    effect="deny",
                    description="The target does not exist in the system.",
                    action=a.key,
                )
                for a in unknown
            ]
            return Verdict(
                allowed=False, requires_approval=False, findings=findings, rules_checked=1
            )

        nodes = {n.id: n for n in graph.nodes}
        facts: dict[str, Any] = {
            "plan": _plan_facts(plan, graph, system),
            "constraints": {**constraints.model_dump(), "epoch_allowance": allowance},
            "evidence": {
                "present": evaluation is not None and baseline is not None,
                "n_sims": evaluation.n_sims if evaluation else 0,
                "availability_drop": (
                    baseline.availability - evaluation.availability
                    if evaluation and baseline
                    else 0.0
                ),
            },
        }
        findings = []
        for rule, expression in self._compiled:
            if rule.scope == "plan":
                if self._matches(expression, facts):
                    findings.append(_finding(rule))
                continue
            for action in plan:
                node = nodes[action.target]
                scoped = {
                    **facts,
                    "action": {"type": action.type.value, "cost": action_cost(system, action)},
                    "node": {
                        "kind": node.kind,
                        "tags": node.tags,
                        "criticality": node.criticality,
                        "belief": float(belief[system.index[node.id]]),
                    },
                }
                if self._matches(expression, scoped):
                    findings.append(_finding(rule, action))
        return Verdict(
            allowed=not any(f.effect == "deny" for f in findings),
            requires_approval=any(f.effect == "require_approval" for f in findings),
            findings=findings,
            rules_checked=len(self._compiled),
        )

    def forbidden_actions(
        self, graph: SystemGraph, system: CompiledSystem, belief: Sequence[float]
    ) -> set[str]:
        """Action keys that can never be allowed on their own, whatever the plan.

        Optimisers use this to search inside the feasible set instead of wasting rollouts.
        """
        out: set[str] = set()
        loose = Constraints(total_budget=10_000, max_availability_sacrifice=1.0)
        for node in graph.nodes:
            for kind in ActionType:
                action = Action(type=kind, target=node.id)
                verdict = self.check(
                    [action],
                    graph=graph,
                    system=system,
                    constraints=loose,
                    allowance=1e9,
                    belief=belief,
                    evaluation=None,
                    baseline=None,
                )
                if any(f.action == action.key for f in verdict.denials):
                    out.add(action.key)
        return out

    @staticmethod
    def _matches(expression: Expression, facts: dict[str, Any]) -> bool:
        try:
            return expression.evaluate(facts)
        except PolicyExpressionError:
            raise
        except (TypeError, ZeroDivisionError) as exc:
            # Fail closed: a rule that cannot be evaluated must not let a plan through.
            raise PolicyExpressionError(f"cannot evaluate {expression.source!r}: {exc}") from exc


def _finding(rule: Rule, action: Action | None = None) -> Finding:
    return Finding(
        rule=rule.id,
        effect=rule.effect,
        description=rule.description,
        action=action.key if action else None,
    )


def _plan_facts(
    plan: Sequence[Action], graph: SystemGraph, system: CompiledSystem
) -> dict[str, Any]:
    isolated = {a.target for a in plan if a.type is ActionType.ISOLATE}
    groups: dict[str, list[str]] = {}
    for node in graph.nodes:
        if node.group:
            groups.setdefault(node.group, []).append(node.id)
    shares = [
        len(isolated & set(members)) / len(members)
        for members in groups.values()
        if len(members) > 1
    ]
    targets = [a.target for a in plan]
    return {
        "cost": plan_cost(system, plan),
        "size": len(plan),
        "isolations": len(isolated),
        "duplicate_targets": len(targets) - len(set(targets)),
        "max_group_isolated": max(shares, default=0.0),
    }
