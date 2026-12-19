"""The auditor: explains a computed audit to an operator, with figures it cannot change."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from adie.agents.loop import run_agent
from adie.agents.prompts import AUDITOR
from adie.agents.providers import Reasoner
from adie.audit.citations import CITATION, Fact, answer_schema, fill
from adie.audit.report import AuditReport
from adie.core.model import SystemGraph
from adie.strategies.base import Emit, Usage

CRITICAL = 0.7
VERBS = {"harden": "hardening", "backup": "a backup for"}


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
    """The figures of a report that are worth explaining, with stable identifiers."""
    name = {n.id: n.name for n in graph.nodes}
    position = {n.node: i for i, n in enumerate(report.nodes)}
    critical = [n.id for n in graph.nodes if n.criticality >= CRITICAL]
    rows: list[tuple[str, str, list[str], bool]] = []
    worst, policy = report.worst_attack, report.policy

    entry = [name[i] for i in worst.entry_points]
    rows.append(
        (
            "service lost in the most damaging attack found, which "
            f"starts on {' and '.join(entry)}",
            f"{worst.service_lost:.0%}",
            entry,
            worst.service_lost >= 0.25,
        )
    )
    for origin in worst.entry_points:
        reach = report.reach[position[origin]]
        targets = sorted((c for c in critical if c != origin), key=lambda c: -reach[position[c]])
        for target in targets[:2]:
            rows.append(
                (
                    f"chance that an attack starting on {name[origin]} reaches the critical node "
                    f"{name[target]}",
                    f"{reach[position[target]]:.0%}",
                    [name[origin], name[target]],
                    False,
                )
            )
    exposed = sorted(
        (n for n in report.nodes if n.node in critical), key=lambda n: (-n.exposure, n.node)
    )
    for k, node in enumerate(exposed[:3]):
        rows.append(
            (
                f"share of attacks starting elsewhere that reach the critical node "
                f"{name[node.node]}",
                f"{node.exposure:.0%}",
                [name[node.node]],
                k == 0 and node.exposure >= 0.5,
            )
        )
    for defence in [d for d in report.defences if d.service_saved > 2 * d.stderr][:3]:
        target = name[defence.action.target]
        verb = VERBS[defence.action.type.value]
        rows.append(
            (
                f"service saved on average by {verb} {target}",
                f"{defence.service_saved:.1%}",
                [target],
                False,
            )
        )
        rows.append((f"cost of {verb} {target}", f"{defence.cost:.1f}", [target], False))
    rows += [
        ("time steps simulated in every attack", str(report.steps), [], False),
        ("test plans tried against the policy", str(policy.plans_tested), [], False),
        ("test plans that the policy blocked", str(policy.denied), [], False),
        (
            "availability lost with the most harmful plan that nobody has to approve",
            f"{policy.availability_lost:.1%}",
            [],
            policy.breached,
        ),
        ("availability loss that the operator accepts", f"{policy.limit:.0%}", [], False),
        (
            "policy rules that no test plan triggered, so the audit says nothing about them",
            str(sum(r.triggered == 0 for r in policy.rules)),
            [],
            False,
        ),
    ]
    return [
        Fact(id=f"F{k}", says=says, value=value, about=about, must_report=must)
        for k, (says, value, about, must) in enumerate(rows, 1)
    ]


def auditor_task(report: AuditReport, graph: SystemGraph, facts: list[Fact]) -> dict[str, Any]:
    """What the auditor reads: the facts, and how the nodes they mention are connected."""
    name = {n.id: n.name for n in graph.nodes}
    mentioned = {n for f in facts for n in f.about}
    return {
        "system": report.domain.replace("_", " "),
        "policy_held": not report.policy.breached,
        "facts": [f.model_dump() for f in facts],
        "links_between_these_nodes": [
            f"{name[e.source]} -> {name[e.target]} ({e.kind})"
            for e in graph.edges
            if name[e.source] in mentioned and name[e.target] in mentioned
        ],
        "rules_never_triggered": [r.id for r in report.policy.rules if r.triggered == 0],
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
        task=auditor_task(report, graph, facts),
        tools={},
        submit_name="submit_explanation",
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
