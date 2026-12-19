"""Agent behaviour with a scripted chat model, including the ways a real model misbehaves."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from adie.agents.providers import Reasoner, get_reasoner
from adie.agents.tools import build_tools, node_table, situation
from adie.core.interventions import Action, action_cost
from adie.strategies.agentic import Hybrid, LlmOnly, MultiAgent, SingleAgent


class Scripted(BaseChatModel):
    """Replies with ``replies(role, messages)``. Counts as a language model."""

    replies: Any

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = next(m.content for m in messages if isinstance(m, SystemMessage))
        role = system.splitlines()[0].removeprefix("Role: ")
        message = self.replies(role, messages)
        message.usage_metadata = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        return ChatResult(generations=[ChatGeneration(message=message)])


def reasoner(replies) -> Reasoner:
    return Reasoner("test:scripted", Scripted(replies=replies), True, False, 4.0, 20.0)


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1", "type": "tool_call"}])


def events(context) -> list[tuple[str, dict]]:
    log: list[tuple[str, dict]] = []
    context.emit = lambda kind, **data: log.append((kind, data))
    return log


def test_usage_and_cost_are_measured(context):
    decision = LlmOnly(reasoner(lambda r, m: call("submit_plan", actions=[], rationale="wait")))
    usage = decision.decide(context).usage
    assert (usage.llm_calls, usage.input_tokens, usage.output_tokens) == (1, 100, 10)
    assert usage.cost_usd == pytest.approx((100 * 4 + 10 * 20) / 1e6)


def test_invalid_arguments_are_returned_to_the_model(context):
    def replies(role, messages):
        errors = [m for m in messages if isinstance(m, ToolMessage) and "error" in m.content]
        if not errors:
            return call("submit_plan", actions=[{"type": "explode", "target": "x"}], rationale="")
        return call("submit_plan", actions=[], rationale="corrected")

    assert LlmOnly(reasoner(replies)).decide(context).rationale == "corrected"


def test_plain_text_answers_get_a_reminder_then_a_safe_default(context):
    log = events(context)
    decision = LlmOnly(reasoner(lambda r, m: AIMessage("I would isolate it."))).decide(context)
    assert decision.actions == []
    assert decision.diagnostics["agent_fallbacks"] == ["llm_only"]
    assert log[-1][1]["ok"] is False


def test_provider_errors_do_not_stop_the_mission(context):
    def replies(role, messages):
        raise ConnectionError("provider is down")

    decision = SingleAgent(reasoner(replies)).decide(context)
    assert decision.actions == []
    hybrid = Hybrid(reasoner(replies)).decide(context)
    assert hybrid.diagnostics["agent_fallbacks"] == ["risk_analyst", "simulation", "planner"]
    assert hybrid.actions, "the hybrid falls back on its optimiser"


def test_unknown_tools_and_nodes_are_reported_to_the_agent(context):
    log = events(context)

    def replies(role, messages):
        tools = [m for m in messages if isinstance(m, ToolMessage)]
        if not tools:
            return call("format_disk")
        if len(tools) == 1:
            assert "no tool named" in tools[0].content
            return call("trace_cascade", node_id="ghost", depth=2)
        assert "unknown node" in tools[1].content
        return call("submit_plan", actions=[], rationale="done")

    assert SingleAgent(reasoner(replies)).decide(context).rationale == "done"
    assert [d["ok"] for k, d in log if k == "tool_result"] == [False]


def test_verifier_sends_illegal_plans_back(context):
    """The planner first isolates two protected nodes, then follows the feedback."""
    protected = [n.id for n in context.graph.nodes if "protected" in n.tags][:1]
    seen: list[int] = []

    def replies(role, messages):
        if role == "risk_analyst":
            return call("submit_risk_assessment", hotspots=[], summary="none")
        if role == "simulation":
            return call("submit_simulation_report", candidates=[], summary="none")
        feedback = "protected-never-isolated" in messages[1].content
        seen.append(feedback)
        bad = [] if feedback else [{"type": "isolate", "target": p} for p in protected]
        return call("submit_plan", actions=bad, rationale="plan")

    log = events(context)
    decision = MultiAgent(reasoner(replies)).decide(context)
    assert seen == [False, True]
    assert decision.actions == []
    assert decision.diagnostics["revisions"] == 1
    verdicts = [d["verdict"]["allowed"] for k, d in log if k == "verification"]
    assert verdicts == [False, True]


def test_stubborn_planner_is_stopped_after_two_revisions(context):
    target = next(n.id for n in context.graph.nodes if "protected" in n.tags)

    def replies(role, messages):
        if role == "risk_analyst":
            return call("submit_risk_assessment", hotspots=[], summary="none")
        if role == "simulation":
            return call("submit_simulation_report", candidates=[], summary="none")
        return call(
            "submit_plan", actions=[{"type": "isolate", "target": target}], rationale="again"
        )

    plain = MultiAgent(reasoner(replies)).decide(context)
    assert plain.diagnostics["revisions"] == 3
    assert not context.check(plain.actions).allowed, "left for the mission gate to block"
    hybrid = Hybrid(reasoner(replies)).decide(context)
    assert context.check(hybrid.actions, "verify").allowed


def test_tools_only_expose_what_they_are_given(context):
    tools = build_tools(context, ["rank_risk"])
    assert list(tools) == ["rank_risk"]
    ranked = tools["rank_risk"].invoke({"top_k": 3})["ranked"]
    assert len(ranked) == 3
    assert ranked[0]["risk_score"] >= ranked[1]["risk_score"]


def test_surrogate_is_never_presented_as_a_language_model():
    surrogate = get_reasoner("surrogate")
    assert not surrogate.is_llm
    assert "not an LLM" in surrogate.label


@pytest.mark.parametrize("spec", ["gpt", "unknown:model"])
def test_bad_reasoner_names(spec):
    with pytest.raises(ValueError, match="reasoner"):
        get_reasoner(spec)


def test_reasoner_is_told_enough_to_price_every_action(context):
    told = situation(context)
    for row in node_table(context, 5):
        for kind, base in told["action_base_costs"].items():
            real = action_cost(context.system, Action(type=kind, target=row["node"]))
            assert base * row["cost_factor"] == pytest.approx(real, abs=0.03)


def test_role_without_simulator_is_not_asked_for_simulations(context):
    def mentions_futures(rules: list[str]) -> bool:
        return any("simulated futures" in r for r in rules)

    assert mentions_futures(situation(context)["policy_rules"])
    assert not mentions_futures(situation(context, can_simulate=False)["policy_rules"])
