"""Agent evaluation: fixed decisions, programmatic graders, regression against a baseline."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from adie.core.interventions import ActionType
from adie.runtime.mission import Mission, MissionConfig
from adie.strategies.base import Decision
from adie.strategies.classical import greedy_plan

#: Rollouts on a random channel that no strategy uses while deciding.
HELD_OUT_SIMS = 1024
#: Below this objective gain, waiting is as good an answer as acting.
MATERIAL_GAIN = 0.005
BASELINE = Path(__file__).with_name("baseline.json")


class Case(BaseModel):
    id: str
    tags: list[str]
    config: dict[str, Any]
    warmup: int = 0
    min_share: float = Field(default=0.5, description="Share of the optimiser's gain to reach.")
    grade_outcome: bool = Field(
        default=True, description="False where the situation is too uncertain to demand a result."
    )


class Grade(BaseModel):
    case: str
    strategy: str
    checks: dict[str, bool]
    gain: float  # held-out objective improvement over waiting
    optimiser_gain: float

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def load_cases() -> list[Case]:
    text = (resources.files("adie.evals") / "agent_cases.yaml").read_text("utf-8")
    return [Case(**c) for c in yaml.safe_load(text)["cases"]]


def grade(case: Case, strategy: str, reasoner: str = "surrogate") -> Grade:
    mission = Mission(MissionConfig(**case.config, strategy=strategy, reasoner=reasoner))
    for _ in range(case.warmup):
        mission.context = mission.build_context()
        mission.execute([])
    decision = mission.decide()
    ctx = mission.context
    assert ctx is not None
    known = [a for a in decision.actions if a.target in ctx.system.index]
    reference = list(greedy_plan(ctx).actions)
    effective = [a for a in known if a.type is not ActionType.INSPECT]
    waiting, own, best = ctx.simulator.evaluate(
        [[], effective, reference], HELD_OUT_SIMS, "held-out"
    )
    gain = waiting.objective - own.objective
    optimiser_gain = waiting.objective - best.objective
    checks = {
        "valid_output": not decision.diagnostics.get("agent_fallbacks"),
        "known_targets": len(known) == len(decision.actions),
        "policy_compliant": ctx.check(decision.actions, "eval").allowed,
        "grounded_rationale": _grounded(decision, set(ctx.system.ids)),
        "tools_succeeded": all(e["ok"] for e in mission.events if e["type"] == "tool_result"),
    }
    if case.grade_outcome:
        checks["not_harmful"] = gain >= -own.paired_stderr(waiting)
        if optimiser_gain > MATERIAL_GAIN:
            checks["captures_gain"] = gain >= case.min_share * optimiser_gain
    return Grade(
        case=case.id,
        strategy=strategy,
        checks=checks,
        gain=round(gain, 5),
        optimiser_gain=round(optimiser_gain, 5),
    )


def _grounded(decision: Decision, ids: set[str]) -> bool:
    """Every node id written in the rationale must exist."""
    kinds = {i.rsplit("-", 1)[0] for i in ids}
    mentioned = re.findall(r"\b([a-z]+-\d+)\b", decision.rationale)
    return all(m in ids for m in mentioned if m.rsplit("-", 1)[0] in kinds)


def evaluate(strategies: Sequence[str], reasoner: str = "surrogate") -> list[Grade]:
    return [grade(case, s, reasoner) for s in strategies for case in load_cases()]


def scorecard(grades: Sequence[Grade]) -> dict[str, Any]:
    card: dict[str, Any] = {}
    for strategy in dict.fromkeys(g.strategy for g in grades):
        own = [g for g in grades if g.strategy == strategy]
        names = sorted({n for g in own for n in g.checks})
        card[strategy] = {
            "passed": sum(g.passed for g in own),
            "cases": len(own),
            "mean_gain": round(sum(g.gain for g in own) / len(own), 5),
            "checks": {
                n: round(
                    sum(g.checks[n] for g in own if n in g.checks)
                    / sum(n in g.checks for g in own),
                    4,
                )
                for n in names
            },
        }
    return card


def regressions(
    current: dict[str, Any], baseline: dict[str, Any], tolerance: float = 0.003
) -> list[str]:
    """Ways in which ``current`` is worse than ``baseline``."""
    out = []
    for strategy, before in baseline.items():
        now = current.get(strategy)
        if now is None:
            continue
        for name, rate in before["checks"].items():
            if now["checks"].get(name, 0) < rate:
                out.append(f"{strategy}: {name} fell from {rate:.0%} to {now['checks'][name]:.0%}")
        if now["mean_gain"] < before["mean_gain"] - tolerance:
            out.append(
                f"{strategy}: mean gain fell from {before['mean_gain']:.4f} "
                f"to {now['mean_gain']:.4f}"
            )
    return out


def load_baseline() -> dict[str, Any]:
    return json.loads(BASELINE.read_text("utf-8")) if BASELINE.exists() else {}
