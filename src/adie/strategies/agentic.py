"""Strategies in which a reasoner (language model or offline surrogate) takes part."""

from __future__ import annotations

from typing import Any

from adie.agents import prompts
from adie.agents.loop import run_agent
from adie.agents.providers import Reasoner
from adie.agents.schemas import PlanProposal
from adie.agents.team import decide_with_team
from adie.agents.tools import build_tools, node_table, situation
from adie.core.interventions import Action
from adie.strategies.base import Decision, DecisionContext, Usage


class _Agentic:
    family = "agentic"

    def __init__(self, reasoner: Reasoner) -> None:
        self.reasoner = reasoner


def _solo(ctx: DecisionContext, reasoner: Reasoner, role: str, **kwargs: Any) -> Decision:
    usage = Usage()
    result = run_agent(
        role=role,
        submit_name="submit_plan",
        schema=PlanProposal,
        reasoner=reasoner,
        emit=ctx.emit,
        usage=usage,
        **kwargs,
    )
    if result is None:
        return Decision(
            actions=[],
            rationale="The agent gave no valid answer, so nothing is proposed.",
            usage=usage,
            diagnostics={"agent_fallbacks": [role]},
        )
    return Decision(
        actions=[Action(**a) for a in result["actions"]],
        rationale=result["rationale"],
        usage=usage,
    )


class LlmOnly(_Agentic):
    key, title = "llm_only", "Reasoner alone"
    summary = "One call on a node table, with no tools and no simulation."

    def decide(self, ctx: DecisionContext) -> Decision:
        return _solo(
            ctx,
            self.reasoner,
            "llm_only",
            prompt=prompts.LLM_ONLY,
            task={
                "situation": situation(ctx, can_simulate=False),
                "nodes": node_table(ctx, 20),
                "action_names": ctx.action_names,
            },
            tools={},
        )


class SingleAgent(_Agentic):
    key, title = "single_agent", "Single agent"
    summary = "One agent with every tool except the optimisers."

    def decide(self, ctx: DecisionContext) -> Decision:
        names = [
            "get_situation",
            "rank_risk",
            "trace_cascade",
            "screen_interventions",
            "simulate_plans",
            "check_policy",
        ]
        return _solo(
            ctx,
            self.reasoner,
            "single_agent",
            prompt=prompts.SINGLE_AGENT,
            task={"goal": "Decide what to do now.", "action_names": ctx.action_names},
            tools=build_tools(ctx, names),
        )


class MultiAgent(_Agentic):
    key, title = "multi_agent", "Multi-agent team"
    summary = "Risk, simulation and planning agents with an independent policy verifier."

    def decide(self, ctx: DecisionContext) -> Decision:
        return decide_with_team(ctx, self.reasoner, hybrid=False)


class Hybrid(_Agentic):
    key, title, family = "hybrid", "Hybrid", "hybrid"
    summary = "The agent team plus classical optimisers, with a computed arbiter."

    def decide(self, ctx: DecisionContext) -> Decision:
        return decide_with_team(ctx, self.reasoner, hybrid=True)
