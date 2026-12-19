"""The multi-agent decision graph.

    risk analyst -> simulation agent -> planner -> policy verifier -> (arbiter) -> decision
                                           ^______________|  denied, at most two revisions

The policy verifier is independent in two ways: its verdict comes from the deterministic policy
engine, and its evidence from random numbers that the other agents never see. The arbiter exists
only in the hybrid variant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from adie.agents import prompts
from adie.agents.loop import run_agent
from adie.agents.providers import Reasoner
from adie.agents.schemas import PlanProposal, RiskAssessment, SimulationReport
from adie.agents.tools import build_tools, node_table
from adie.core.interventions import Action
from adie.strategies.base import Decision, DecisionContext, Usage, describe
from adie.strategies.classical import REFINE_SIMS, greedy_plan

MAX_REVISIONS = 2
ARBITRATION_SIMS = 512


class TeamState(TypedDict):
    risk: dict[str, Any]
    candidates: list[dict[str, Any]]
    proposal: dict[str, Any]
    feedback: list[dict[str, Any]]
    revisions: int
    decision: dict[str, Any]


@dataclass
class TeamRuntime:
    ctx: DecisionContext
    reasoner: Reasoner
    hybrid: bool
    usage: Usage = field(default_factory=Usage)
    fallbacks: list[str] = field(default_factory=list)

    def agent(self, role: str, **kwargs: Any) -> dict[str, Any] | None:
        result = run_agent(
            role=role,
            reasoner=self.reasoner,
            emit=self.ctx.emit,
            usage=self.usage,
            **kwargs,
        )
        if result is None:
            self.fallbacks.append(role)
        return result


def _limits(ctx: DecisionContext) -> dict[str, Any]:
    return {
        "allowance": round(ctx.allowance, 2),
        "remaining_budget": round(ctx.remaining_budget, 2),
        "decisions_left": ctx.epochs_left,
        "max_actions": ctx.constraints.max_actions,
        "max_isolations": ctx.constraints.max_isolations,
    }


def _risk(state: TeamState, runtime: Runtime[TeamRuntime]) -> dict[str, Any]:
    rt = runtime.context
    result = rt.agent(
        "risk_analyst",
        prompt=prompts.RISK_ANALYST,
        task={"goal": "Assess the current risk.", "step": rt.ctx.step},
        tools=build_tools(rt.ctx, ["get_situation", "rank_risk", "trace_cascade"]),
        submit_name="submit_risk_assessment",
        schema=RiskAssessment,
    )
    if result is None:
        result = {
            "hotspots": [{"node": r["node"]} for r in node_table(rt.ctx, 7)],
            "information_gaps": [],
            "summary": "Computed ranking, because the analyst gave no valid answer.",
        }
    return {"risk": result}


def _simulate(state: TeamState, runtime: Runtime[TeamRuntime]) -> dict[str, Any]:
    rt, ctx = runtime.context, runtime.context.ctx
    names = ["screen_interventions", "simulate_plans"] + ["run_optimizer"] * rt.hybrid
    result = rt.agent(
        "simulation",
        prompt=prompts.SIMULATION,
        task={
            "goal": "Find and test candidate plans.",
            "risk_summary": state["risk"]["summary"],
            "hotspots": [h["node"] for h in state["risk"]["hotspots"]],
            "limits": _limits(ctx),
        },
        tools=build_tools(ctx, names),
        submit_name="submit_simulation_report",
        schema=SimulationReport,
    )
    plans = [[Action(**a) for a in c["actions"]] for c in (result or {}).get("candidates", [])]
    if rt.hybrid:
        # The optimiser's plan is always available, even if the agent ignored or lost it.
        plans.append(list(greedy_plan(ctx).actions))
    plans = [p for p in plans if p and all(a.target in ctx.system.index for a in p)]
    ranked = sorted(ctx.simulator.evaluate(plans, REFINE_SIMS), key=lambda e: e.objective)
    unique = list({e.actions: e for e in ranked}.values())
    return {
        "candidates": [
            {**e.summary(), "actions": [a.model_dump(mode="json") for a in e.actions]}
            for e in unique[:5]
        ]
    }


def _plan(state: TeamState, runtime: Runtime[TeamRuntime]) -> dict[str, Any]:
    rt, ctx = runtime.context, runtime.context.ctx
    result = rt.agent(
        "planner",
        prompt=prompts.PLANNER,
        task={
            "goal": "Choose the plan to execute now.",
            "risk_summary": state["risk"]["summary"],
            "information_gaps": [
                g for g in state["risk"]["information_gaps"] if g in ctx.system.index
            ],
            "candidates": state["candidates"],
            "limits": _limits(ctx),
            "verifier_feedback": state["feedback"],
            "action_names": ctx.action_names,
        },
        tools=build_tools(ctx, ["simulate_plans", "check_policy"]),
        submit_name="submit_plan",
        schema=PlanProposal,
    )
    if result is None:
        best = state["candidates"][0]["actions"] if state["candidates"] else []
        result = {
            "actions": best,
            "rationale": "Best simulated candidate, because the planner gave no valid answer.",
        }
    return {"proposal": result}


def _verify(state: TeamState, runtime: Runtime[TeamRuntime]) -> dict[str, Any]:
    ctx = runtime.context.ctx
    plan = _actions(state["proposal"])
    ctx.emit("agent_started", agent="policy_verifier")
    verdict = ctx.check(plan, channel="verify")
    ctx.emit(
        "verification",
        agent="policy_verifier",
        revision=state["revisions"],
        plan=[a.key for a in plan],
        verdict=verdict.model_dump(),
    )
    if verdict.allowed:
        return {"feedback": []}
    return {
        "feedback": [*state["feedback"], verdict.model_dump()],
        "revisions": state["revisions"] + 1,
    }


def _after_verify(state: TeamState, runtime: Runtime[TeamRuntime]) -> str:
    if state["feedback"] and state["revisions"] <= MAX_REVISIONS:
        return "plan"
    return "arbitrate" if runtime.context.hybrid else "conclude"


def _conclude(state: TeamState, runtime: Runtime[TeamRuntime]) -> dict[str, Any]:
    return {"decision": {**state["proposal"], "source": "planner"}}


def _arbitrate(state: TeamState, runtime: Runtime[TeamRuntime]) -> dict[str, Any]:
    """Pick the plan on computed merit among those policy allows.

    The planner's choice stands unless another plan is better by more than one standard error
    of the paired difference, on rollouts nobody has optimised against. Rollouts cannot price
    information, so an inspection counts as a pure cost here and rarely survives. That is
    deliberate: adding inspections back raised the loss (research/ablate_inspections.py).
    """
    ctx = runtime.context.ctx
    planner = tuple(_actions(state["proposal"]))
    pool = [planner, *(tuple(_actions(c)) for c in state["candidates"]), ()]
    pool = [p for p in dict.fromkeys(pool) if ctx.check(p, channel="verify").allowed]
    results = ctx.simulator.evaluate(pool, ARBITRATION_SIMS, "arbitrate")
    best = min(results, key=lambda e: e.objective)
    chosen, source = best, "optimiser or agent candidate"
    if pool[0] == planner:
        own = results[0]
        if best is own or own.objective - best.objective <= own.paired_stderr(best):
            chosen, source = own, "planner"
    (baseline,) = ctx.simulator.evaluate([[]], ARBITRATION_SIMS, "arbitrate")
    ctx.emit(
        "arbitration",
        agent="arbiter",
        source=source,
        options=[e.summary() for e in results],
        chosen=[a.key for a in chosen.actions],
    )
    rationale = describe(ctx, chosen, baseline)
    if source == "planner":
        rationale = f"{state['proposal']['rationale']} {rationale}"
    return {
        "decision": {
            "actions": [a.model_dump(mode="json") for a in chosen.actions],
            "rationale": rationale,
            "source": source,
        }
    }


def _actions(plan: dict[str, Any]) -> list[Action]:
    return [Action(**a) for a in plan["actions"]]


def _build() -> Any:
    graph = StateGraph(TeamState, context_schema=TeamRuntime)
    graph.add_node("assess_risk", _risk)
    graph.add_node("simulate", _simulate)
    graph.add_node("plan", _plan)
    graph.add_node("verify", _verify)
    graph.add_node("arbitrate", _arbitrate)
    graph.add_node("conclude", _conclude)
    graph.add_edge(START, "assess_risk")
    graph.add_edge("assess_risk", "simulate")
    graph.add_edge("simulate", "plan")
    graph.add_edge("plan", "verify")
    graph.add_conditional_edges("verify", _after_verify, ["plan", "arbitrate", "conclude"])
    graph.add_edge("arbitrate", END)
    graph.add_edge("conclude", END)
    return graph.compile(name="decision_team", checkpointer=False)


TEAM = _build()


def decide_with_team(ctx: DecisionContext, reasoner: Reasoner, *, hybrid: bool) -> Decision:
    runtime = TeamRuntime(ctx, reasoner, hybrid)
    state = TEAM.invoke(
        {
            "risk": {},
            "candidates": [],
            "proposal": {},
            "feedback": [],
            "revisions": 0,
            "decision": {},
        },
        config={"run_name": "hybrid" if hybrid else "multi_agent", "tags": ["adie"]},
        context=runtime,
    )
    decision = state["decision"]
    return Decision(
        actions=_actions(decision),
        rationale=decision["rationale"],
        usage=runtime.usage,
        diagnostics={
            "source": decision["source"],
            "revisions": state["revisions"],
            "agent_fallbacks": runtime.fallbacks,
        },
    )
