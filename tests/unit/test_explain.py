"""The auditor can explain an audit, and cannot change it."""

import json

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from adie.agents.providers import Reasoner
from adie.audit import run_audit
from adie.audit.citations import Fact, answer_schema, fill, problems
from adie.audit.explain import audit_facts, auditor_task, explain_audit
from adie.audit.report import AuditRequest
from adie.runtime.mission import MissionConfig

FACTS = [
    Fact(id="F1", says="service lost", value="40%", about=["Power zone 1"], must_report=True),
    Fact(id="F2", says="plans tried", value="583"),
]
NAMES = {"Power zone 1", "Power zone 12"}


class Scripted(BaseChatModel):
    """Gives prepared answers, and keeps what it was sent."""

    answers: list[dict]
    seen: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        turn = sum(isinstance(m, AIMessage) for m in messages)
        args = self.answers[min(turn, len(self.answers) - 1)]
        call = {"name": "submit_explanation", "args": args, "id": f"c{turn}", "type": "tool_call"}
        message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Power zone 1 costs {F1} of service.", None),
        ("Power zone 1 costs 40% of service.", "must be citations"),
        ("Power zone 1 costs {F1} over 24 steps.", "must be citations"),
        ("Power zone 1 costs {F9} of service.", "F9 does not exist"),
        ("Power zone 12 costs {F1} of service.", "F1 is about Power zone 1"),
        ("Power zone 1 is at risk.", "no fact is cited"),
    ],
)
def test_a_finding_is_refused_when_a_figure_is_invented_or_misplaced(text, expected):
    found = problems("Worst attack", text, FACTS, NAMES)
    assert (found == []) if expected is None else any(expected in p for p in found)


def test_a_severe_fact_cannot_be_left_out():
    schema = answer_schema(FACTS, NAMES)
    with pytest.raises(ValueError, match="F1 must be reported"):
        schema.model_validate({"findings": [{"title": "Policy", "text": "{F2} plans were tried."}]})
    assert fill("It costs {F1}, after {F2} plans.", FACTS) == "It costs 40%, after 583 plans."


@pytest.fixture(scope="module")
def audited():
    request = AuditRequest(environment="infrastructure", size=20, steps=12, n_sims=100)
    graph = MissionConfig(environment="infrastructure", size=20, steps=12).scenario().graph
    return run_audit(request), graph


def names(graph):
    return [n.name for n in graph.nodes]


def good_answer(facts):
    """One finding per severe fact, or the first fact when none is severe."""
    chosen = [f for f in facts if f.must_report] or facts[:1]
    return {
        "findings": [
            {"title": "Finding", "text": f"{' and '.join(f.about)}: {{{f.id}}}."} for f in chosen
        ]
    }


def test_the_auditor_corrects_itself_and_code_writes_the_figures(audited):
    report, graph = audited
    facts = audit_facts(report, graph)
    assert len({f.id for f in facts}) == len(facts)
    # A figure in the wording of a fact could not be repeated without breaking the contract.
    assert not [f.says for f in facts if problems(f.says, f"{{{f.id}}}", facts, set(names(graph)))]
    assert f"{report.worst_attack.service_lost:.0%}" == facts[0].value
    invented = {"findings": [{"title": "Finding", "text": "An attack costs 99% of service."}]}
    model = Scripted(answers=[invented, good_answer(facts)])
    result = explain_audit(report, graph, Reasoner("test:scripted", model, True, True, 0.0, 0.0))
    assert len(model.seen) == 2
    assert "figures must be citations" in str(model.seen[1][-1].content)
    assert result.findings
    for finding in result.findings:
        assert "{" not in finding.text
        assert all(f.value in finding.text for f in finding.facts)


def test_three_bad_answers_leave_the_computed_findings_alone(audited):
    report, graph = audited
    model = Scripted(answers=[{"findings": []}])
    result = explain_audit(report, graph, Reasoner("test:scripted", model, True, True, 0.0, 0.0))
    assert len(model.seen) == 3
    assert result.findings == []


def test_the_request_holds_only_what_the_audit_computed(audited):
    report, graph = audited
    task = auditor_task(report, graph, audit_facts(report, graph))
    text = json.dumps(task)
    assert task["links_between_these_nodes"]
    assert len(text) < 12_000
    assert all(n.id not in text for n in graph.nodes)
