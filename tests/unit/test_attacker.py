"""The budgeted search for the most damaging pair of entry points."""

from __future__ import annotations

import pytest

from adie.audit import attacker as atk
from adie.audit.attack import AttackSimulator
from adie.core import Edge, Node, SystemGraph
from adie.runtime.mission import MissionConfig

METHODS = {
    "attacker": lambda sim, b: atk.attacker(sim, budget=b),
    "two_best": lambda sim, b: atk.two_best(sim, budget=b),
    "greedy": lambda sim, b: atk.greedy(sim, budget=b),
    "random": lambda sim, b: atk.random_pairs(sim, budget=b, seed=5),
}


@pytest.fixture(scope="module")
def sim() -> AttackSimulator:
    graph = (
        MissionConfig(environment="cybersecurity", size=28, seed=60000, steps=24).scenario().graph
    )
    return AttackSimulator(graph.compile(), steps=24, seed=60000)


@pytest.mark.parametrize("name", list(METHODS))
def test_returns_a_valid_pair_within_budget(sim, name):
    budget = sim.system.n * 80
    found = METHODS[name](sim, budget)
    a, b = found.pair
    assert 0 <= a < b < sim.system.n  # distinct, ordered, in range
    assert isinstance(a, int)
    assert isinstance(b, int)
    assert found.rollouts <= budget


@pytest.mark.parametrize("name", ["attacker", "two_best", "greedy"])
def test_the_search_is_deterministic(sim, name):
    budget = sim.system.n * 80
    assert METHODS[name](sim, budget).pair == METHODS[name](sim, budget).pair


def test_two_complementary_clusters_force_the_pair():
    """Each entry owns a disjoint block of critical nodes, so the worst pair is both entries."""
    nodes = [Node(id="ea", name="ea", kind="entry", criticality=0.1, hazard=0, recovery=0.02)]
    edges = []
    for _block, entry in enumerate(["ea", "eb"]):
        if entry == "eb":
            nodes.append(
                Node(id="eb", name="eb", kind="entry", criticality=0.1, hazard=0, recovery=0.02)
            )
        for i in range(4):
            node = f"{entry}-c{i}"
            nodes.append(
                Node(id=node, name=node, kind="svc", criticality=1.0, hazard=0, recovery=0.02)
            )
            edges.append(Edge(source=entry, target=node, propagation=0.9))
    # A decoy entry with a stronger single blast but a cluster that overlaps nobody else.
    nodes.append(Node(id="ed", name="ed", kind="entry", criticality=0.1, hazard=0, recovery=0.02))
    for i in range(3):
        node = f"ed-c{i}"
        nodes.append(Node(id=node, name=node, kind="svc", criticality=0.8, hazard=0, recovery=0.02))
        edges.append(Edge(source="ed", target=node, propagation=0.9))
    system = SystemGraph(name="two", domain="custom", nodes=nodes, edges=edges).compile()
    sim = AttackSimulator(system, steps=20, seed=1)

    pair = atk.attacker(sim, budget=system.n * 200).pair
    names = {system.ids[pair[0]], system.ids[pair[1]]}
    assert names == {"ea", "eb"}


def test_attacker_is_at_least_as_damaging_as_random(sim):
    """On the same system, the pair the search chooses is confirmed no worse than random's."""
    budget = sim.system.n * 80
    pairs = [
        list(atk.attacker(sim, budget=budget).pair),
        list(atk.random_pairs(sim, budget=budget, seed=5).pair),
    ]
    damage = sim.run(pairs, n_sims=4000, channel="judge").mean_lost()
    assert damage[0] >= damage[1]
