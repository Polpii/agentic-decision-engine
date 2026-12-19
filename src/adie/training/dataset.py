"""Requests exactly as a reasoner receives them, with scored candidate plans.

The role is ``llm_only``: one call, no tool except the final answer. Every candidate passes the
policy gate and only names nodes that the request shows, so that no label teaches a model to
invent identifiers. Its loss is the expected mission loss from this decision on, if nothing else
is done later, over worlds that are consistent with the sensor history.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr

from adie.agents.providers import Reasoner
from adie.agents.surrogate import SurrogateChatModel
from adie.core.interventions import Action, ActionType
from adie.core.rng import stream
from adie.runtime.mission import MissionConfig
from adie.strategies.agentic import LlmOnly
from adie.strategies.base import DecisionContext
from adie.strategies.classical import RuleBased, cross_entropy_plan, greedy_plan
from adie.training.episodes import JUDGE_WORLDS, Moment, play

#: First seed and number of seeds of each split. Splits never share a world.
SPLITS = {"train": (10_000, 10_000), "validation": (20_000, 1_000), "judge": (30_000, 1_000)}
#: The published study and the final judgement of the planned agents.
RESERVED = (*range(5000, 5040), *range(6000, 6040))

N_CANDIDATES = 8
BEHAVIOURS = ("wait", "greedy", "random")
_ROLE = {"system": "system", "human": "user"}


class _Recorder(SurrogateChatModel):
    """The surrogate, keeping what it was sent."""

    _tools: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _messages: list[BaseMessage] = PrivateAttr(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self._tools = [convert_to_openai_tool(t) for t in tools]
        return super().bind_tools(tools, **kwargs)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if not any(isinstance(m, AIMessage) for m in messages):
            self._messages = list(messages)
        return super()._generate(messages, *args, **kwargs)


def record(ctx: DecisionContext) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[Action]]:
    """Messages and tools of the request, and the surrogate's answer to it."""
    model = _Recorder()
    decision = LlmOnly(Reasoner("recorder", model, False, True, 0.0, 0.0)).decide(ctx)
    messages = [{"role": _ROLE[m.type], "content": str(m.content)} for m in model._messages]
    return messages, model._tools, decision.actions


@dataclass
class _Shown(DecisionContext):
    """A decision whose optimisers may only use the nodes shown in the request."""

    shown: frozenset[str] = frozenset()

    def candidates(self, nodes: Sequence[str] | None = None) -> list[Action]:
        ids = nodes if nodes is not None else self.system.ids
        return super().candidates([i for i in ids if i in self.shown])


def restrict(ctx: DecisionContext, shown: frozenset[str]) -> DecisionContext:
    return _Shown(**{f.name: getattr(ctx, f.name) for f in fields(DecisionContext)}, shown=shown)


def random_plan(ctx: DecisionContext, rng: np.random.Generator) -> list[Action]:
    """A plan that respects the rules, drawn among likely targets and all others."""
    pool = [a for a in ctx.candidates() if a.type is not ActionType.INSPECT]
    weight = np.array([0.05 + float(ctx.belief[ctx.system.index[a.target]]) for a in pool])
    plan: list[Action] = []
    if not pool:
        return plan
    size = int(rng.integers(1, ctx.constraints.max_actions + 1))
    for i in rng.choice(len(pool), len(pool), replace=False, p=weight / weight.sum()):
        if len(plan) == size:
            break
        if ctx.fits([*plan, pool[i]]):
            plan.append(pool[i])
    return plan


def candidates(
    moment: Moment, shown: frozenset[str], surrogate: list[Action], rng: np.random.Generator
) -> list[tuple[str, list[Action]]]:
    """Distinct permitted plans, with the name of the method that produced each one."""
    ctx, informed = restrict(moment.context, shown), restrict(moment.informed(), shown)
    greedy = list(greedy_plan(ctx).actions)
    best = list(greedy_plan(informed).actions)
    proposals = [
        ("wait", []),
        ("greedy", greedy),
        ("informed_greedy", best),
        ("informed_cem", list(cross_entropy_plan(informed).actions)),
        ("rule_based", RuleBased().decide(ctx).actions),
        ("surrogate", surrogate),
        ("informed_first_action", best[:1]),
    ]
    out: list[tuple[str, list[Action]]] = []
    seen: set[frozenset[str]] = set()
    for attempt in range(60):
        name, plan = proposals[attempt] if attempt < len(proposals) else ("random", [])
        if name == "random":
            plan = random_plan(ctx, rng)
        key = frozenset(a.key for a in plan)
        if key not in seen and ctx.check(plan).allowed:
            seen.add(key)
            out.append((name, plan))
        if len(out) == N_CANDIDATES:
            break
    return out


def explain(ctx: DecisionContext, plan: list[Action]) -> str:
    """A rationale that only uses figures present in the request."""
    if not plan:
        return "No action is worth its cost now, so the budget is kept for later decisions."
    nodes = {n.id: n for n in ctx.graph.nodes}
    parts = []
    for a in plan:
        p = float(ctx.belief[ctx.system.index[a.target]])
        parts.append(
            f"{ctx.action_names[a.type.value]} on {a.target} (failure probability {p:.0%}, "
            f"criticality {nodes[a.target].criticality:.2f})"
        )
    return f"{'; '.join(parts)}. Total cost {ctx.cost(plan):.1f} of {ctx.allowance:.1f} allowed."


def features(messages: list[dict[str, str]]) -> dict[str, float]:
    """Flat numeric view of the request, and of nothing else, for non-language baselines."""
    task = json.loads(messages[1]["content"])
    s = task["situation"]
    out = {k: float(v) for k, v in s.items() if isinstance(v, int | float)}
    reading = {"failed": 1.0, "healthy": 0.0, "no data": -1.0}
    for k, row in enumerate(task["nodes"]):
        for name in ("failure_probability", "criticality", "cost_factor", "risk_score"):
            out[f"node{k}.{name}"] = float(row[name])
        out[f"node{k}.reading"] = reading[row["reading"]]
        out[f"node{k}.protected"] = float("protected" in row["tags"])
    return out


def examples(
    environment: str, uncertainty: float, seed: int, split: str
) -> Iterator[dict[str, Any]]:
    """One record per decision of one mission."""
    first, count = SPLITS[split]
    if seed in RESERVED or not first <= seed < first + count:
        raise ValueError(f"seed {seed} does not belong to the {split} split")
    rng = stream(seed, "dataset", environment, round(uncertainty * 100))
    behaviour = BEHAVIOURS[int(rng.integers(len(BEHAVIOURS)))]

    def act(moment: Moment) -> list[Action]:
        if behaviour == "wait":
            return []
        if behaviour == "greedy":
            return list(greedy_plan(moment.context).actions)
        return random_plan(moment.context, rng)

    config = MissionConfig(environment=environment, uncertainty=uncertainty, seed=seed)
    for moment in play(config, act):
        ctx = moment.context
        messages, tools, surrogate = record(ctx)
        shown = frozenset(n["node"] for n in json.loads(messages[1]["content"])["nodes"])
        plans = candidates(moment, shown, surrogate, rng)
        # What the planner achieves when it may use every node.
        reference = list(greedy_plan(ctx).actions)
        *scores, unrestricted = moment.simulator.evaluate(
            [*(p for _, p in plans), reference], JUDGE_WORLDS, "judge"
        )
        yield {
            "id": f"{environment}-{uncertainty}-{seed}-{ctx.step}",
            "split": split,
            "environment": environment,
            "uncertainty": uncertainty,
            "seed": seed,
            "step": ctx.step,
            "reached_by": behaviour,
            "messages": messages,
            "tools": tools,
            "candidates": [
                {
                    "plan": {
                        "actions": [a.model_dump(mode="json") for a in plan],
                        "rationale": explain(ctx, plan),
                    },
                    "source": source,
                    "loss_mean": round(score.loss_mean, 6),
                    "loss_se": round(score.stderr, 6),
                    # Same worlds for all plans, so this is the error that matters in a ranking.
                    "diff_to_wait": round(score.loss_mean - scores[0].loss_mean, 6),
                    "diff_se": round(score.paired_stderr(scores[0]), 6),
                    "n_worlds": score.n_sims,
                }
                for (source, plan), score in zip(plans, scores, strict=True)
            ],
            "unrestricted_greedy_diff_to_wait": round(
                unrestricted.loss_mean - scores[0].loss_mean, 6
            ),
            "features": features(messages),
        }
