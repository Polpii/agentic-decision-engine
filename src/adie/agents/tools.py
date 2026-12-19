"""Computational tools that agents call. Every number an agent quotes comes from here."""

from __future__ import annotations

from typing import Any, Literal

import networkx as nx
import numpy as np
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from adie.agents.schemas import CandidatePlan
from adie.core.interventions import BASE_COST, DESCRIPTIONS, Action
from adie.strategies.base import DecisionContext
from adie.strategies.classical import (
    REFINE_SIMS,
    cross_entropy_plan,
    greedy_plan,
    milp_plan,
    node_scores,
    screen,
)

READINGS = {1: "failed", 0: "healthy", -1: "no data"}


class _Empty(BaseModel):
    pass


class _TopK(BaseModel):
    top_k: int = Field(default=8, ge=1, le=20)


class _Trace(BaseModel):
    node_id: str
    depth: int = Field(default=3, ge=1, le=4)


class _Nodes(BaseModel):
    node_ids: list[str] = Field(min_length=1, max_length=12)


class _Plans(BaseModel):
    plans: list[CandidatePlan] = Field(min_length=1, max_length=8)


class _Method(BaseModel):
    method: Literal["greedy", "milp", "cross_entropy"]


def situation(ctx: DecisionContext, can_simulate: bool = True) -> dict[str, Any]:
    """What every reasoner needs to know. Without a simulator, evidence rules are left out."""
    c = ctx.constraints
    return {
        "step": ctx.step,
        "decisions_left": ctx.epochs_left,
        "n_nodes": ctx.system.n,
        "failure_means": ctx.failed_term,
        "expected_failed_nodes": round(float(ctx.belief.sum()), 2),
        "nodes_without_data": int((ctx.reading < 0).sum()),
        "allowance": round(ctx.allowance, 2),
        "remaining_budget": round(ctx.remaining_budget, 2),
        "max_actions": c.max_actions,
        "max_isolations": c.max_isolations,
        "max_availability_sacrifice": c.max_availability_sacrifice,
        "action_effects": {k.value: v for k, v in DESCRIPTIONS.items()},
        "action_base_costs": {k.value: v for k, v in BASE_COST.items()},
        "cost_rule": "An action costs its base cost times the cost_factor of its node.",
        "new_data": "Sensors report again at every step, but some stay dark. Failures keep "
        "spreading until the next decision.",
        "policy_rules": [
            f"[{r.effect}] {r.description}"
            for r in ctx.policy.rules
            if can_simulate or r.id != "evidence-required"
        ],
    }


def node_table(ctx: DecisionContext, top_k: int) -> list[dict[str, Any]]:
    scores = node_scores(ctx)
    nodes = {n.id: n for n in ctx.graph.nodes}
    out = []
    for i in np.argsort(-scores, kind="stable")[:top_k]:
        node = nodes[ctx.system.ids[i]]
        out.append(
            {
                "node": node.id,
                "kind": node.kind,
                "tags": node.tags,
                "group": node.group,
                "failure_probability": round(float(ctx.belief[i]), 3),
                "reading": READINGS[int(ctx.reading[i])],
                "criticality": round(node.criticality, 2),
                "cost_factor": round(node.cost_factor, 2),
                "risk_score": round(float(scores[i]), 3),
            }
        )
    return out


def build_tools(ctx: DecisionContext, names: list[str]) -> dict[str, BaseTool]:
    """Tools bound to one decision. ``names`` limits what a given agent can reach."""

    def known(ids: list[str]) -> list[str]:
        return [i for i in ids if i in ctx.system.index]

    def get_situation() -> dict[str, Any]:
        return situation(ctx)

    def rank_risk(top_k: int = 8) -> dict[str, Any]:
        return {"ranked": node_table(ctx, top_k)}

    def trace_cascade(node_id: str, depth: int = 3) -> dict[str, Any]:
        if node_id not in ctx.system.index:
            return {"error": f"unknown node {node_id}"}
        graph = nx.DiGraph()
        for s, t in zip(*np.nonzero(ctx.system.edge_hazard), strict=True):
            # Shortest path on hazards' negative log gives the most likely propagation path.
            p = -np.expm1(-float(ctx.system.edge_hazard[s, t] * ctx.system.vulnerability[t]))
            graph.add_edge(ctx.system.ids[s], ctx.system.ids[t], cost=-np.log(max(p, 1e-9)))
        if node_id not in graph:
            return {"origin": node_id, "reached": []}
        near = nx.single_source_shortest_path_length(graph, node_id, cutoff=depth)
        cost, paths = nx.single_source_dijkstra(graph.subgraph(near), node_id, weight="cost")
        reached = [
            {
                "node": n,
                "path": paths[n],
                "one_pass_probability": round(float(np.exp(-c)), 4),
                "criticality": round(float(ctx.system.criticality[ctx.system.index[n]]), 2),
            }
            for n, c in cost.items()
            if n != node_id
        ]
        reached.sort(key=lambda r: -r["one_pass_probability"] * r["criticality"])
        return {"origin": node_id, "reached": reached[:8]}

    def screen_interventions(node_ids: list[str]) -> dict[str, Any]:
        ids = known(node_ids)
        if not ids:
            return {"error": "no known node id given"}
        baseline, singles = screen(ctx, ids)
        return {
            "baseline_objective": round(baseline.objective, 4),
            "actions": [
                {
                    "type": e.actions[0].type.value,
                    "target": e.actions[0].target,
                    "cost": round(e.cost, 2),
                    "objective_change": round(e.objective - baseline.objective, 4),
                }
                for e in singles[:15]
            ],
        }

    def simulate_plans(plans: list[CandidatePlan]) -> dict[str, Any]:
        valid: list[list[Action]] = []
        errors = []
        for k, plan in enumerate(plans):
            bad = [a.target for a in plan.actions if a.target not in ctx.system.index]
            if bad:
                errors.append(f"plan {k}: unknown nodes {bad}")
            else:
                valid.append(list(plan.actions))
        baseline, *results = ctx.simulator.evaluate([[], *valid], REFINE_SIMS)
        return {
            "baseline": baseline.summary(),
            "plans": [_result(e) for e in results],
            "errors": errors,
        }

    def run_optimizer(method: str) -> dict[str, Any]:
        solver = {"greedy": greedy_plan, "milp": milp_plan, "cross_entropy": cross_entropy_plan}
        return {"method": method, "plan": _result(solver[method](ctx))}

    def check_policy(actions: list[Action]) -> dict[str, Any]:
        return ctx.check(actions).model_dump()

    specs: dict[str, tuple[Any, type[BaseModel], str]] = {
        "get_situation": (
            get_situation,
            _Empty,
            "Budget, limits, policy rules, action effects and how much is unobserved.",
        ),
        "rank_risk": (
            rank_risk,
            _TopK,
            "Rank nodes by failure probability times the criticality exposed downstream.",
        ),
        "trace_cascade": (
            trace_cascade,
            _Trace,
            "Most likely propagation paths from a node, on the estimated dependency graph.",
        ),
        "screen_interventions": (
            screen_interventions,
            _Nodes,
            "Simulate every permitted single action on the given nodes. Negative "
            "objective_change is an improvement. Inspections have no simulated effect.",
        ),
        "simulate_plans": (
            simulate_plans,
            _Plans,
            "Monte Carlo evaluation of complete plans, compared with doing nothing. "
            "A lower objective is better.",
        ),
        "run_optimizer": (
            run_optimizer,
            _Method,
            "Search the whole network for a good plan with a classical optimiser.",
        ),
        "check_policy": (
            check_policy,
            CandidatePlan,
            "Deterministic policy check of a plan. Any deny finding blocks execution.",
        ),
    }
    return {
        name: StructuredTool.from_function(
            func=specs[name][0], name=name, args_schema=specs[name][1], description=specs[name][2]
        )
        for name in names
    }


def _result(evaluation: Any) -> dict[str, Any]:
    return {
        **evaluation.summary(),
        "actions": [a.model_dump(mode="json") for a in evaluation.actions],
    }


def digest(name: str, result: dict[str, Any]) -> str:
    """One line describing a tool result, for the activity feed."""
    if "error" in result:
        return str(result["error"])
    match name:
        case "get_situation":
            return (
                f"{result['expected_failed_nodes']} nodes expected {result['failure_means']}, "
                f"{result['nodes_without_data']} without data, allowance {result['allowance']}"
            )
        case "rank_risk":
            top = result["ranked"][:3]
            return ", ".join(f"{r['node']} ({r['failure_probability']:.0%})" for r in top)
        case "trace_cascade":
            if not result["reached"]:
                return f"{result['origin']} reaches nothing"
            return " → ".join(result["reached"][0]["path"])
        case "screen_interventions":
            if not result["actions"]:
                return "no permitted action on these nodes"
            a = result["actions"][0]
            return (
                f"{len(result['actions'])} actions, best {a['type']} {a['target']} "
                f"({a['objective_change']:+.4f})"
            )
        case "simulate_plans":
            if not result["plans"]:
                return "no valid plan to simulate"
            best = min(p["objective"] for p in result["plans"])
            return (
                f"{len(result['plans'])} plans, best objective {best:.4f} "
                f"against {result['baseline']['objective']:.4f} for waiting"
            )
        case "run_optimizer":
            plan = result["plan"]
            return (
                f"{result['method']}: {len(plan['actions'])} actions, "
                f"objective {plan['objective']:.4f}"
            )
        case "check_policy":
            denied = [f["rule"] for f in result["findings"] if f["effect"] == "deny"]
            if denied:
                return "denied by " + ", ".join(sorted(set(denied)))
            return "allowed, approval needed" if result["requires_approval"] else "allowed"
    return ""
