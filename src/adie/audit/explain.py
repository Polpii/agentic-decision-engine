"""The auditor: explains a computed audit to an operator, with figures it cannot change."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from adie.agents.loop import run_agent
from adie.agents.prompts import AUDITOR
from adie.agents.providers import Reasoner
from adie.audit.attack import strongest_route, transmission
from adie.audit.citations import CITATION, Fact, answer_schema, fill
from adie.audit.report import AuditReport
from adie.core.model import SystemGraph
from adie.strategies.base import Emit, Usage

CRITICAL = 0.7
#: Chances below this are not shown to the auditor.
WORTH_SAYING = 0.05
SUBMIT = "submit_explanation"
VERBS = {"harden": "harden", "backup": "add a backup for"}


class ExplainedFinding(BaseModel):
    title: str
    text: str
    facts: list[Fact]


class Explanation(BaseModel):
    """Empty when the model gave no valid answer. The computed findings are then shown alone."""

    author: str
    findings: list[ExplainedFinding] = Field(default_factory=list)
    usage: Usage


def audit_facts(report: AuditReport, graph: SystemGraph) -> list[Fact]:
    """What is worth explaining in a report, with stable identifiers.

    Counts of test plans and unused rules are left to the fixed sentences: they say how the policy
    was tested, and are easily mistaken for events.
    """
    system = graph.compile()
    name = [n.name for n in graph.nodes]
    index = system.index
    critical = [i for i, n in enumerate(graph.nodes) if n.criticality >= CRITICAL]
    chance = transmission(system)
    out: list[Fact] = []

    def add(kind: str, says: str, value: str, nodes: Sequence[int], **more: Any) -> str:
        key = f"{kind}{1 + sum(f.id[0] == kind for f in out)}"
        about = list(dict.fromkeys(name[i] for i in nodes))
        out.append(Fact(id=key, says=says, value=value, about=about, **more))
        return key

    worst, policy = report.worst_attack, report.policy
    entry = [index[i] for i in worst.entry_points]
    add(
        "F",
        "share of the whole system's service lost, averaged over time, in the most damaging attack "
        f"found, which starts on {' and '.join(name[i] for i in entry)}",
        f"{worst.service_lost:.0%}",
        entry,
        must_report=worst.service_lost >= 0.25,
    )
    for origin in entry:
        reach = report.reach[origin]
        targets = sorted((c for c in critical if c != origin), key=lambda c: -reach[c])
        for target in [t for t in targets[:2] if reach[t] >= WORTH_SAYING]:
            route = strongest_route(chance, origin, target)
            shown = add(
                "P",
                f"strongest route from {name[origin]} to {name[target]}",
                " -> ".join(name[i] for i in route),
                route,
            )
            add(
                "F",
                f"chance that an attack starting on {name[origin]} reaches the critical node "
                f"{name[target]}, over all routes",
                f"{reach[target]:.0%}",
                [origin, target],
                needs=shown,
            )
    exposed = sorted(critical, key=lambda i: (-report.nodes[i].exposure, i))
    for k, i in enumerate(exposed[:3]):
        exposure = report.nodes[i].exposure
        add(
            "F",
            f"chance that the critical node {name[i]} is reached by an attack that starts on "
            "another node picked at random",
            f"{exposure:.0%}",
            [i],
            must_report=k == 0 and exposure >= 0.5,
        )
    for defence in [d for d in report.defences if d.service_saved > 2 * d.stderr][:3]:
        i = index[defence.action.target]
        action = add(
            "A",
            f"permanent protection of {name[i]}, tested in the audit",
            f"{VERBS[defence.action.type.value]} {name[i]}",
            [i],
        )
        add(
            "F",
            f"share of the whole system's service saved by action {{{action}}}, on average over "
            "attacks starting anywhere",
            f"{defence.service_saved:.1%}",
            [i],
            needs=action,
        )
        add(
            "F",
            f"cost of action {{{action}}}, in budget units",
            f"{defence.cost:.1f}",
            [i],
            needs=action,
        )
    plan = policy.worst_unattended
    lost, limit = f"{policy.availability_lost:.1%}", f"{policy.limit:.1%}"
    if policy.breached:
        compared = "more than the operator accepts"
    elif lost != limit and policy.availability_lost < policy.limit:
        compared = "less than the operator accepts"
    else:
        compared = "not clearly different from what the operator accepts"
    harm = add(
        "F",
        "availability that would be lost with the most harmful tested plan that needs no approval, "
        f"which is {compared}",
        lost,
        [],
        must_report=policy.breached,
    )
    add(
        "F",
        "largest loss of availability that the operator accepts from a plan",
        limit,
        [],
        needs=harm,
    )
    if policy.breached:
        steps = " and ".join(f"{a.type.value} {name[index[a.target]]}" for a in plan)
        add(
            "A",
            "rule to add, because this plan now runs without approval",
            f"require approval for a plan such as: {steps}",
            [index[a.target] for a in plan],
        )
    return out


def auditor_task(report: AuditReport, facts: list[Fact]) -> dict[str, Any]:
    """What the auditor reads. Everything that it may say is in here."""

    def listed(kind: str) -> list[dict[str, Any]]:
        return [f.model_dump(exclude_defaults=True) for f in facts if f.id[0] == kind]

    return {
        "system": report.domain.replace("_", " "),
        "policy": "Bypassed. One tested plan costs more availability than the operator accepts, "
        "and nobody has to approve it."
        if report.policy.breached
        else "Held. Among the tested plans that need no approval, none costs clearly more "
        "availability than the operator accepts. Other plans were not tested.",
        "figures": listed("F"),
        "routes": listed("P"),
        "actions": listed("A"),
        "assumptions": report.assumptions,
    }


def explain_audit(
    report: AuditReport,
    graph: SystemGraph,
    reasoner: Reasoner,
    emit: Emit = lambda *_, **__: None,
) -> Explanation:
    facts = audit_facts(report, graph)
    usage = Usage()
    answer = run_agent(
        role="auditor",
        prompt=AUDITOR,
        task=auditor_task(report, facts),
        tools={},
        submit_name=SUBMIT,
        schema=answer_schema(facts, {n.name for n in graph.nodes}),
        reasoner=reasoner,
        emit=emit,
        usage=usage,
        max_turns=3,
    )
    known = {f.id: f for f in facts}
    return Explanation(
        author=reasoner.label,
        usage=usage,
        findings=[
            ExplainedFinding(
                title=fill(f["title"], facts),
                text=fill(f["text"], facts),
                facts=[
                    known[c] for c in dict.fromkeys(CITATION.findall(f"{f['title']} {f['text']}"))
                ],
            )
            for f in (answer or {"findings": []})["findings"]
        ],
    )
