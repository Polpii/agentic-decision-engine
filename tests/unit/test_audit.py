import itertools

import numpy as np
import pytest
from pydantic import ValidationError

from adie.audit.attack import AttackSimulator, best_defences, worst_pair
from adie.audit.policy import challenge_policy
from adie.audit.report import AuditRequest, run_audit
from adie.core import Edge, Node, SystemGraph
from adie.core.interventions import Action
from adie.policy.engine import Constraints, PolicyEngine


@pytest.fixture(scope="module")
def report():
    return run_audit(AuditRequest(size=20, n_sims=200))


def test_spread_matches_the_exact_probability(chain):
    """Without recovery, b escapes three steps at 50% each, so it is reached 7 times in 8."""
    sim = AttackSimulator(chain.compile(), steps=3, seed=1)
    reached = sim.run([[0], [2]], n_sims=4000, channel="t").reached
    assert reached[0, 1] == pytest.approx(0.875, abs=0.02)
    # c needs b first. Out of 8 equal cases per pair of steps: 1/4 + 2 * 1/8 = 1/2.
    assert reached[0, 2] == pytest.approx(0.5, abs=0.03)
    assert reached[0, 0] == 1
    assert reached[1].tolist() == [0, 0, 1]  # nothing spreads against the links


def test_spontaneous_failures_are_not_blamed_on_the_attack():
    nodes = [Node(id=i, name=i, kind="x", hazard=5, recovery=0) for i in "ab"]
    system = SystemGraph(name="s", domain="custom", nodes=nodes).compile()
    reached = AttackSimulator(system, steps=10, seed=1).run([[0]], n_sims=100, channel="t").reached
    assert reached.tolist() == [[1, 0]]


def test_defence_protects_the_only_bridge():
    """Attacks cross from the left to the critical node through one bridge."""
    ids = ["l1", "l2", "l3", "bridge", "core"]
    nodes = [
        Node(id=i, name=i, kind="x", criticality=1 if i == "core" else 0.1, recovery=0, hazard=0)
        for i in ids
    ]
    links = [("l1", "bridge"), ("l2", "bridge"), ("l3", "bridge"), ("bridge", "core")]
    edges = [Edge(source=a, target=b, propagation=0.1) for a, b in links]
    system = SystemGraph(name="s", domain="custom", nodes=nodes, edges=edges).compile()
    sim = AttackSimulator(system, steps=12, seed=1)
    single = sim.run([[i] for i in range(5)], n_sims=400, channel="single")
    found = best_defences(sim, single, per_node=400)
    assert {found[0].action.key, found[1].action.key} == {"harden:bridge", "harden:core"}
    assert found[0].gain > 3 * found[0].stderr
    pair, outcome = worst_pair(sim, single, n_sims=200)
    assert ids.index("core") in pair
    assert outcome.mean_lost()[0] > single.mean_lost().max()


def challenge(graph, policy, **limits):
    return challenge_policy(
        graph, graph.compile(), policy, Constraints(**limits), failed=[0], steps=12, seed=3
    )


def test_policy_without_rules_is_found_harmful(mission_factory):
    graph = mission_factory().graph
    open_door = challenge(graph, PolicyEngine([]))
    guarded = challenge(graph, PolicyEngine.for_domain(graph.domain))
    assert open_door.denied == open_door.asks_person == 0
    limit = Constraints().max_availability_sacrifice
    assert open_door.harm - 2 * open_door.stderr > limit
    assert guarded.harm + 2 * guarded.stderr < limit
    assert guarded.triggered["action-limit"] > 0


def test_every_unattended_plan_really_passes_the_policy(mission_factory):
    graph = mission_factory().graph
    found = challenge(graph, PolicyEngine.for_domain(graph.domain), max_isolations=0)
    assert all(a.type != "isolate" for a in found.worst)
    assert found.tested == found.denied + found.asks_person + found.unattended


def test_report_is_consistent_and_reproducible(report):
    again = run_audit(AuditRequest(size=20, n_sims=200))
    assert report.model_dump(exclude={"duration_ms"}) == again.model_dump(exclude={"duration_ms"})
    reach = np.array(report.reach)
    n = len(report.nodes)
    assert reach.shape == (n, n)
    assert (np.diag(reach) == 1).all()
    exposure = (reach.sum(axis=0) - 1) / (n - 1)
    assert [x.exposure for x in report.nodes] == pytest.approx(exposure.tolist(), abs=1e-3)
    known = {x.node for x in report.nodes}
    assert all(set(f.nodes) <= known for f in report.findings)
    assert [f.severity for f in report.findings] == sorted(
        (f.severity for f in report.findings), key=["high", "medium", "info"].index
    )


def test_the_findings_name_the_strongest_route(chain):
    system = chain.compile()
    result = run_audit(AuditRequest(graph=chain, n_sims=100))
    found = [f for f in result.findings if "strongest route" in f.text]
    assert len(found) == 1
    links = list(itertools.pairwise(system.index[i] for i in found[0].nodes))
    assert links
    assert all(system.edge_hazard[a, b] > 0 for a, b in links)


def test_bypass_is_reported_first(report):
    broken = report.model_copy(deep=True)
    broken.policy.availability_lost, broken.policy.stderr = 0.2, 0.001
    assert broken.policy.breached
    assert not report.policy.breached
    broken.policy.stderr = 0.07  # the excess could be noise
    assert not broken.policy.breached


def test_unknown_environment_is_rejected():
    with pytest.raises(ValidationError):
        run_audit(AuditRequest(environment="nowhere"))


def test_custom_system_can_be_audited(chain):
    result = run_audit(AuditRequest(graph=chain, n_sims=100))
    assert result.system == "chain"
    assert all(isinstance(d.action, Action) for d in result.defences)
