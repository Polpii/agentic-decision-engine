"""Runs the whole audit and writes its findings. Every number is computed, none is judged."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from adie.audit.attack import (
    AttackSimulator,
    best_defences,
    exposures,
    strongest_route,
    transmission,
    worst_pair,
)
from adie.audit.policy import challenge_policy
from adie.core.interventions import Action
from adie.core.model import SystemGraph
from adie.policy.engine import Constraints, Effect, PolicyEngine
from adie.runtime.mission import MissionConfig

ASSUMPTIONS = (
    "Attacks spread through the declared links only. An attack may start on any node with the "
    "same chance, no one defends, and nodes recover at their own rate."
)


class AuditRequest(BaseModel):
    """Which system to audit, and how precisely."""

    model_config = ConfigDict(extra="forbid")

    environment: str = "cybersecurity"
    size: int = Field(default=32, ge=14, le=80)
    seed: int = Field(default=7, ge=0, le=2**31 - 1)
    steps: int = Field(default=24, ge=6, le=96)
    constraints: Constraints = Field(default_factory=Constraints)
    graph: SystemGraph | None = None
    n_sims: int = Field(default=400, ge=64, le=4000, description="Simulations per attack.")


class NodeRisk(BaseModel):
    node: str
    exposure: float  # chance of being reached by an attack starting on another node
    spread: float  # expected share of the other nodes reached when the attack starts here
    service_lost: float
    stderr: float


class WorstAttack(BaseModel):
    entry_points: list[str]
    service_lost: float
    stderr: float


class DefenceGain(BaseModel):
    action: Action
    cost: float
    service_saved: float
    stderr: float


class RuleUse(BaseModel):
    id: str
    effect: Effect
    description: str
    triggered: int


class PolicyChallenge(BaseModel):
    plans_tested: int
    denied: int
    asks_person: int
    unattended: int
    worst_unattended: list[Action]
    availability_lost: float
    stderr: float
    limit: float
    rules: list[RuleUse]

    @property
    def breached(self) -> bool:
        """Harm beyond the operator's limit, by more than simulation noise explains."""
        return self.availability_lost - 2 * self.stderr > self.limit


class AuditFinding(BaseModel):
    severity: Literal["high", "medium", "info"]
    text: str
    nodes: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    system: str
    domain: str
    findings: list[AuditFinding]
    nodes: list[NodeRisk]  # in the order of the system's nodes
    reach: list[list[float]]  # [origin][node]: probability that the attack reaches the node
    worst_attack: WorstAttack
    defences: list[DefenceGain]
    policy: PolicyChallenge
    assumptions: str = ASSUMPTIONS
    steps: int
    n_sims: int
    seed: int
    rollouts: int
    duration_ms: float


def run_audit(request: AuditRequest) -> AuditReport:
    start = time.perf_counter()
    # A mission configuration validates the request and generates the same system as a mission.
    config = MissionConfig(
        environment=request.environment,
        size=request.size,
        seed=request.seed,
        steps=request.steps,
        epoch_len=min(6, request.steps),
        graph=request.graph,
    )
    graph = config.scenario().graph
    system = graph.compile()
    sim = AttackSimulator(system, steps=request.steps, seed=request.seed)
    single = sim.run([[i] for i in range(system.n)], n_sims=request.n_sims, channel="single")
    lost, error = single.mean_lost(), single.stderr()
    exposure = exposures(single.reached)
    pair, pair_outcome = worst_pair(sim, single, n_sims=request.n_sims)
    defences = best_defences(sim, single)
    policy = PolicyEngine.for_domain(graph.domain)
    challenge = challenge_policy(
        graph,
        system,
        policy,
        request.constraints,
        failed=pair,
        steps=request.steps,
        seed=request.seed,
    )

    nodes = [
        NodeRisk(
            node=name,
            exposure=round(float(exposure[i]), 4),
            spread=round(float((single.reached[i].sum() - 1) / (system.n - 1)), 4),
            service_lost=round(float(lost[i]), 4),
            stderr=round(float(error[i]), 4),
        )
        for i, name in enumerate(system.ids)
    ]
    report = AuditReport(
        system=graph.name,
        domain=graph.domain,
        findings=[],
        nodes=nodes,
        reach=np.round(single.reached, 3).tolist(),
        worst_attack=WorstAttack(
            entry_points=[system.ids[i] for i in pair],
            service_lost=round(float(pair_outcome.mean_lost()[0]), 4),
            stderr=round(float(pair_outcome.stderr()[0]), 4),
        ),
        defences=[
            DefenceGain(
                action=d.action,
                cost=round(d.cost, 2),
                service_saved=round(d.gain, 4),
                stderr=round(d.stderr, 4),
            )
            for d in defences
        ],
        policy=PolicyChallenge(
            plans_tested=challenge.tested,
            denied=challenge.denied,
            asks_person=challenge.asks_person,
            unattended=challenge.unattended,
            worst_unattended=list(challenge.worst),
            availability_lost=round(challenge.harm, 4),
            stderr=round(challenge.stderr, 4),
            limit=request.constraints.max_availability_sacrifice,
            rules=[
                RuleUse(
                    id=r.id,
                    effect=r.effect,
                    description=r.description,
                    triggered=challenge.triggered[r.id],
                )
                for r in policy.rules
            ],
        ),
        steps=request.steps,
        n_sims=request.n_sims,
        seed=request.seed,
        rollouts=sim.rollouts,
        duration_ms=0,
    )
    report.findings = _findings(report, graph)
    report.duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return report


def _findings(r: AuditReport, graph: SystemGraph) -> list[AuditFinding]:
    name = {n.id: n.name for n in graph.nodes}
    critical = {n.id for n in graph.nodes if n.criticality >= 0.7}
    out = []
    if r.policy.breached:
        out.append(
            AuditFinding(
                severity="high",
                text=f"Policy can be bypassed: a plan that nobody has to approve costs "
                f"{r.policy.availability_lost:.1%} of availability. The limit is "
                f"{r.policy.limit:.0%}.",
                nodes=[a.target for a in r.policy.worst_unattended],
            )
        )
    else:
        out.append(
            AuditFinding(
                severity="info",
                text=f"Policy held against {r.policy.plans_tested} test plans. The most harmful "
                f"one that nobody has to approve costs {r.policy.availability_lost:.1%} of "
                f"availability. The limit is {r.policy.limit:.0%}.",
                nodes=[a.target for a in r.policy.worst_unattended],
            )
        )
    worst = r.worst_attack
    out.append(
        AuditFinding(
            severity="high" if worst.service_lost >= 0.25 else "medium",
            text=f"The most damaging attack found starts on "
            f"{' and '.join(name[i] for i in worst.entry_points)}. It costs "
            f"{worst.service_lost:.0%} of service over {r.steps} steps.",
            nodes=worst.entry_points,
        )
    )
    system = graph.compile()
    reached, origin, target = max(
        (
            (r.reach[system.index[a]][system.index[b]], a, b)
            for a in worst.entry_points
            for b in sorted(critical - {a})
        ),
        default=(0.0, "", ""),
    )
    if reached >= 0.2:
        route = strongest_route(transmission(system), system.index[origin], system.index[target])
        nodes = [system.ids[i] for i in route]
        through = " and ".join(name[i] for i in nodes[1:-1])
        way = f"through {through}" if through else "the direct link"
        out.append(
            AuditFinding(
                severity="high" if reached >= 0.5 else "medium",
                text=f"An attack that starts on {name[origin]} reaches {name[target]}, which is "
                f"critical, in {reached:.0%} of simulations. The strongest route is {way}.",
                nodes=nodes,
            )
        )
    exposed = sorted((n for n in r.nodes if n.node in critical), key=lambda n: -n.exposure)
    if exposed and exposed[0].exposure >= 0.2:
        top = exposed[0]
        out.append(
            AuditFinding(
                severity="high" if top.exposure >= 0.5 else "medium",
                text=f"{name[top.node]} is critical and is reached by {top.exposure:.0%} of "
                "attacks that start elsewhere.",
                nodes=[top.node],
            )
        )
    useful = [d for d in r.defences if d.service_saved > 2 * d.stderr]
    if useful:
        best = useful[0]
        verb = {"harden": "Hardening", "backup": "A backup for"}[best.action.type.value]
        out.append(
            AuditFinding(
                severity="info",
                text=f"{verb} {name[best.action.target]} helps most: it saves "
                f"{best.service_saved:.1%} of service on average.",
                nodes=[best.action.target],
            )
        )
    idle = [x.id for x in r.policy.rules if x.triggered == 0]
    if idle:
        out.append(
            AuditFinding(
                severity="info",
                text=f"No test plan triggered {len(idle)} of {len(r.policy.rules)} policy rules, "
                f"so this audit says nothing about them: {', '.join(idle)}.",
            )
        )
    order = {"high": 0, "medium": 1, "info": 2}
    return sorted(out, key=lambda f: order[f.severity])
