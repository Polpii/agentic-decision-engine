"""Offline surrogate reasoner: a deterministic stand-in for a language model.

THIS IS NOT A LANGUAGE MODEL. It implements LangChain's chat model interface with fixed rules,
so that the whole agent stack (prompts, tool calls, structured outputs, LangGraph control flow,
policy feedback) runs and can be tested without network access or cost.

Consequences for research: results obtained with the surrogate measure the *orchestration* and
its tools, given a simple bounded reasoner. They say nothing about how well an actual language
model would reason. Run experiments with a real model to study that question.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable

Call = tuple[str, dict[str, Any]]


class SurrogateChatModel(BaseChatModel):
    """Rule-based chat model that plays each agent role with a limited attention span."""

    @property
    def _llm_type(self) -> str:
        return "adie-surrogate"

    def bind_tools(
        self, tools: Sequence[Any], **kwargs: Any
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self.bind(tool_names=[getattr(t, "name", None) or t["name"] for t in tools])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = next(str(m.content) for m in messages if isinstance(m, SystemMessage))
        role = system.splitlines()[0].removeprefix("Role: ").strip()
        task = json.loads(next(str(m.content) for m in messages if isinstance(m, HumanMessage)))
        results: dict[str, list[dict[str, Any]]] = {}
        for m in messages:
            if isinstance(m, ToolMessage) and m.name:
                results.setdefault(m.name, []).append(json.loads(str(m.content)))
        calls = _ROLES[role](task, results, kwargs.get("tool_names", []))
        turn = sum(isinstance(m, AIMessage) for m in messages)
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"{role}-{turn}-{k}", "type": "tool_call"}
                for k, (name, args) in enumerate(calls)
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


Results = dict[str, list[dict[str, Any]]]


def _risk_analyst(task: dict[str, Any], results: Results, tools: list[str]) -> list[Call]:
    if "get_situation" not in results:
        return [("get_situation", {})]
    if "rank_risk" not in results:
        return [("rank_risk", {"top_k": 10})]
    ranked = results["rank_risk"][0]["ranked"]
    if "trace_cascade" not in results:
        return [("trace_cascade", {"node_id": r["node"], "depth": 3}) for r in ranked[:2]]
    hotspots = [
        {
            "node": r["node"],
            "severity": _severity(r["failure_probability"]),
            "reason": f"Failure probability {r['failure_probability']:.0%}, criticality "
            f"{r['criticality']}, reading: {r['reading']}.",
        }
        for r in ranked[:7]
    ]
    gaps = _gaps(ranked)
    paths = [t["reached"][0]["path"] for t in results["trace_cascade"] if t.get("reached")]
    summary = f"{hotspots[0]['node']} carries the highest risk score."
    if paths:
        summary += f" Its most exposed path is {' → '.join(paths[0])}."
    if gaps:
        summary += f" The state of {', '.join(gaps)} is unclear."
    return [
        (
            "submit_risk_assessment",
            {"hotspots": hotspots, "information_gaps": gaps, "summary": summary},
        )
    ]


def _simulation(task: dict[str, Any], results: Results, tools: list[str]) -> list[Call]:
    if "screen_interventions" not in results:
        calls: list[Call] = [("screen_interventions", {"node_ids": task["hotspots"]})]
        if "run_optimizer" in tools:
            calls += [
                ("run_optimizer", {"method": "greedy"}),
                ("run_optimizer", {"method": "cross_entropy"}),
            ]
        return calls
    if "simulate_plans" not in results:
        plans = _compose(results["screen_interventions"][0], task["limits"])
        if plans:
            return [("simulate_plans", {"plans": plans})]
    tested = [p for r in results.get("simulate_plans", []) for p in r["plans"]]
    baseline = [r["baseline"]["objective"] for r in results.get("simulate_plans", [])]
    tested += [r["plan"] for r in results.get("run_optimizer", [])]
    tested.sort(key=lambda p: p["objective"])
    if baseline:
        tested = [p for p in tested if p["objective"] < baseline[0]]
    unique: list[dict[str, Any]] = []
    for p in tested:
        if p["actions"] not in [u["actions"] for u in unique]:
            unique.append(p)
    summary = (
        f"Best candidate: {len(unique[0]['actions'])} actions, "
        f"objective {unique[0]['objective']:.4f}."
        if unique
        else "No tested plan improves on waiting."
    )
    candidates = [{"actions": p["actions"]} for p in unique[:4]]
    return [("submit_simulation_report", {"candidates": candidates, "summary": summary})]


def _planner(task: dict[str, Any], results: Results, tools: list[str]) -> list[Call]:
    checks = results.get("check_policy", [])
    plan = _first_plan(task)
    for verdict in checks:
        plan = _without_denied(plan, verdict)
    if not checks or (not checks[-1]["allowed"] and len(checks) < 3 and plan):
        return [("check_policy", {"actions": plan})]
    return [("submit_plan", {"actions": plan, "rationale": _explain(plan, task)})]


def _single_agent(task: dict[str, Any], results: Results, tools: list[str]) -> list[Call]:
    if "get_situation" not in results:
        return [("get_situation", {}), ("rank_risk", {"top_k": 6})]
    if "screen_interventions" not in results:
        ids = [r["node"] for r in results["rank_risk"][0]["ranked"]]
        return [("screen_interventions", {"node_ids": ids})]
    if "simulate_plans" not in results:
        plans = _compose(results["screen_interventions"][0], results["get_situation"][0])
        if not plans:
            return [
                ("submit_plan", {"actions": [], "rationale": "No tested action beats waiting."})
            ]
        return [("simulate_plans", {"plans": plans})]
    simulated = results["simulate_plans"][0]
    best = min(simulated["plans"], key=lambda p: p["objective"])
    plan = best["actions"] if best["objective"] < simulated["baseline"]["objective"] else []
    checks = results.get("check_policy", [])
    for verdict in checks:
        plan = _without_denied(plan, verdict)
    if not checks:
        return [("check_policy", {"actions": plan})]
    return [("submit_plan", {"actions": plan, "rationale": _explain(plan, task)})]


def _llm_only(task: dict[str, Any], results: Results, tools: list[str]) -> list[Call]:
    """Fixed rule of thumb on the node table. Its errors are properties of this rule only."""
    plan: list[dict[str, str]] = []
    base = {"isolate": 2.0, "restore": 4.0, "harden": 3.0}
    left = task["situation"]["allowance"]
    for r in task["nodes"]:
        if len(plan) == min(4, task["situation"]["max_actions"]):
            break
        if r["failure_probability"] >= 0.5:
            kind = "isolate" if r["criticality"] < 0.6 else "restore"
        elif r["failure_probability"] >= 0.2:
            kind = "harden"
        else:
            continue
        cost = base[kind] * r["cost_factor"]
        if cost <= left:
            plan.append({"type": kind, "target": r["node"]})
            left -= cost
    return [("submit_plan", {"actions": plan, "rationale": _explain(plan, task)})]


_ROLES = {
    "risk_analyst": _risk_analyst,
    "simulation": _simulation,
    "planner": _planner,
    "single_agent": _single_agent,
    "llm_only": _llm_only,
}


def _severity(p: float) -> str:
    return "high" if p >= 0.6 else "medium" if p >= 0.25 else "low"


def _gaps(ranked: list[dict[str, Any]]) -> list[str]:
    return [
        r["node"]
        for r in ranked
        if r["reading"] == "no data"
        and 0.15 < r["failure_probability"] < 0.85
        and r["criticality"] >= 0.5
    ][:2]


def _compose(screening: dict[str, Any], limits: dict[str, Any]) -> list[dict[str, Any]]:
    """Nested plans made of the best action per node: top one, three and five."""
    plan: list[dict[str, str]] = []
    spent, isolations = 0.0, 0
    for a in screening.get("actions", []):
        if a["objective_change"] >= 0 or a["target"] in {x["target"] for x in plan}:
            continue
        isolating = a["type"] == "isolate"
        if spent + a["cost"] > limits["allowance"] or len(plan) >= limits["max_actions"]:
            continue
        if isolating and isolations >= limits["max_isolations"]:
            continue
        plan.append({"type": a["type"], "target": a["target"]})
        spent += a["cost"]
        isolations += isolating
    sizes = sorted({min(k, len(plan)) for k in (1, 3, 5)} - {0})
    return [{"actions": plan[:k]} for k in sizes]


def _first_plan(task: dict[str, Any]) -> list[dict[str, str]]:
    candidates = task["candidates"]
    plan = [dict(a) for a in candidates[0]["actions"]] if candidates else []
    for verdict in task.get("verifier_feedback", []):
        plan = _without_denied(plan, verdict)
    cost = candidates[0]["cost"] if candidates else 0.0
    used = {a["target"] for a in plan}
    for node in task["information_gaps"]:
        # An inspection costs at most 1 for every node of the built-in environments.
        if (
            node not in used
            and cost + 1 <= task["limits"]["allowance"]
            and len(plan) < task["limits"]["max_actions"]
        ):
            plan.append({"type": "inspect", "target": node})
            cost += 1
    return plan


def _without_denied(plan: list[dict[str, str]], verdict: dict[str, Any]) -> list[dict[str, str]]:
    denied = [f for f in verdict["findings"] if f["effect"] == "deny"]
    if not denied:
        return plan
    keys = {f["action"] for f in denied if f["action"]}
    if keys:
        return [a for a in plan if f"{a['type']}:{a['target']}" not in keys]
    return plan[:-1]


def _explain(plan: list[dict[str, str]], task: dict[str, Any]) -> str:
    if not plan:
        return "Waiting keeps budget for later, because no tested action clearly helps now."
    names = task.get("action_names", {})
    parts = [f"{names.get(a['type'], a['type']).lower()} on {a['target']}" for a in plan]
    return f"Proposed: {'; '.join(parts)}."
