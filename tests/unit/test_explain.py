"""The auditor can explain an audit, and cannot change it."""

import itertools
import json

import numpy as np
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from adie.agents.providers import Reasoner
from adie.audit import run_audit
from adie.audit.attack import AttackSimulator, strongest_route, transmission
from adie.audit.citations import Fact, answer_schema, fill, problems
from adie.audit.explain import audit_facts, auditor_task, explain_audit
from adie.audit.report import AuditRequest
from adie.core.interventions import Action
from adie.core.model import Edge, Node, SystemGraph
from adie.runtime.mission import MissionConfig
from adie.training.audits import request

ZONE, PUMP = "Power zone 1", "Pump 3"
FACTS = [
    Fact(id="F1", says="service lost", value="40%", about=[ZONE], must_report=True),
    Fact(id="F2", says="plans tried", value="583"),
    Fact(id="F3", says="chance to reach", value="70%", about=[ZONE, PUMP], needs="P1"),
    Fact(id="F4", says="service saved", value="2%", about=[PUMP], needs="A1"),
    Fact(id="P1", says="route", value="Power zone 1 -> Pump 3", about=[ZONE, PUMP]),
    Fact(id="A1", says="protection", value="harden Pump 3", about=[PUMP]),
]
NAMES = {ZONE, "Power zone 12", PUMP}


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
        ("Power zone 1 costs {F1}, and A1 helps.", "write {A1} with its braces"),
        ("Power zone 12 costs {F1} of service.", "F1 is about Power zone 1"),
        ("Power zone 1 is at risk.", "no fact is cited"),
        ("{F3} of attacks follow {P1}.", None),
        ("{F3} of attacks go from Power zone 1 to Pump 3.", "F3 has to be cited together with P1"),
        ("Power zone 1 costs {F1} and feeds Pump 3.", "no cited fact is about Pump 3"),
        ("Power zone 1 -> Pump 3 in {F3} of attacks: {P1}.", "arrows are only for citations"),
        ("The operator could {A1}, which saves {F4}.", None),
        ("Hardening works: {A1} saves {F4}.", None),
        ("Hardening Pump 3 saves {F4}.", "F4 has to be cited together with A1"),
        ("Power zone 1 costs {F1}. Isolate it.", '"Isolate" is an action'),
        ("The operator could {A1} or give it a backup.", '"backup" is an action'),
    ],
)
def test_a_finding_is_refused_when_a_figure_is_invented_or_misplaced(text, expected):
    found = problems("Result", text, FACTS, NAMES)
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
    """One finding per severe fact, or the first fact if none is severe, and one action."""
    chosen = [f for f in facts if f.must_report] or facts[:1]
    chosen += [f for f in facts if f.needs and f.needs[0] == "A"][:1]
    return {
        "findings": [
            {
                "title": "Finding",
                "text": f"{' and '.join(f.about)}: {{{f.id}}}."
                + (f" The operator could {{{f.needs}}}." if f.needs else ""),
            }
            for f in chosen
        ]
    }


def test_the_auditor_corrects_itself_and_code_writes_the_figures(audited):
    report, graph = audited
    facts = audit_facts(report, graph)
    assert len({f.id for f in facts}) == len(facts)
    # A figure in the wording of a fact could not be repeated without breaking the contract.
    for f in facts:
        cited = "".join(f"{{{c}}}" for c in (f.id, f.needs) if c)
        found = problems(f.says, cited, facts, names(graph))
        assert not [p for p in found if "figures" in p or "braces" in p]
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
    task = auditor_task(report, audit_facts(report, graph))
    text = json.dumps(task)
    assert task["figures"]
    assert task["routes"]
    assert len(text) < 12_000
    assert all(n.id not in text for n in graph.nodes)


def test_every_route_follows_declared_links(audited):
    report, graph = audited
    name = {n.id: n.name for n in graph.nodes}
    links = {(name[e.source], name[e.target]) for e in graph.edges if e.propagation > 0}
    routes = [f for f in audit_facts(report, graph) if f.id[0] == "P"]
    for route in routes:
        nodes = route.value.split(" -> ")
        assert len(nodes) > 1
        assert set(itertools.pairwise(nodes)) <= links


def test_the_strongest_route_is_the_best_of_all_routes():
    rng = np.random.default_rng(0)
    for _ in range(30):
        chance = rng.random((5, 5)) * (rng.random((5, 5)) < 0.4)
        options = [
            (0, *middle, 4) for k in range(4) for middle in itertools.permutations([1, 2, 3], k)
        ]
        worth = {r: np.prod([chance[a, b] for a, b in itertools.pairwise(r)]) for r in options}
        best = max(worth.values())
        route = strongest_route(chance, 0, 4)
        assert (route == []) if best == 0 else worth[tuple(route)] == pytest.approx(best)


def test_a_link_carries_a_failure_as_often_as_in_simulation():
    nodes = [Node(id="a", name="A", kind="x", recovery=0.2), Node(id="b", name="B", kind="x")]
    edges = [Edge(source="a", target="b", propagation=0.1)]
    system = SystemGraph(name="pair", domain="test", nodes=nodes, edges=edges).compile()
    expected = transmission(system)[0, 1]
    assert expected == pytest.approx(0.1 / (1 - 0.9 * 0.8))
    seen = AttackSimulator(system, steps=60, seed=1).run([[0]], n_sims=4000, channel="t").reached
    assert seen[0, 1] == pytest.approx(expected, abs=0.04)


def test_a_bypassed_policy_must_be_reported_with_the_plan_that_shows_it(audited):
    report, graph = audited
    action = Action(type="isolate", target=graph.nodes[0].id)
    policy = report.policy.model_copy(
        update={"availability_lost": 0.5, "stderr": 0.0, "worst_unattended": [action]}
    )
    broken = report.model_copy(update={"policy": policy})
    facts = audit_facts(broken, graph)
    assert [f.value for f in facts if f.must_report][-1] == "50.0%"
    assert facts[-1].value == f"require approval for a plan such as: isolate {graph.nodes[0].name}"
    assert auditor_task(broken, facts)["policy"].startswith("Bypassed")


def test_training_requests_stay_in_their_split():
    row = request("development", 0)
    assert row == request("development", 0)
    facts = [Fact(**f) for f in row["facts"]]
    answer_schema(facts, row["names"]).model_validate(good_answer(facts))
    with pytest.raises(ValueError, match="does not belong"):
        request("validation", 1_000)
