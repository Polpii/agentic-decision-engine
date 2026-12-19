from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from adie.core import (
    Action,
    ActionType,
    BeliefFilter,
    Edge,
    Node,
    ObjectiveWeights,
    PlanSimulator,
    SensorModel,
    SystemGraph,
    World,
    estimated_system,
)
from adie.core.interventions import Persistent, PlanEffects
from adie.core.objective import cvar
from adie.core.rng import stream


def act(kind: str, target: str) -> Action:
    return Action(type=ActionType(kind), target=target)


def simulator(graph: SystemGraph, belief: list[float], **overrides) -> PlanSimulator:
    options = {
        "horizon": 8, "outcome_share": 1.0, "epoch_len": 4, "total_budget": 20.0,
        "weights": ObjectiveWeights(), "parameter_sigma": 0.0, "seed": 1,
    }  # fmt: skip
    system = graph.compile()
    return PlanSimulator(
        system, np.array(belief), Persistent.none(system.n), **{**options, **overrides}
    )


class TestGraph:
    def test_rejects_unknown_edge_endpoint(self, chain):
        with pytest.raises(ValidationError, match="unknown node"):
            SystemGraph(
                name="x", domain="x", nodes=chain.nodes, edges=[Edge(source="a", target="zzz")]
            )

    def test_rejects_duplicate_ids(self):
        node = Node(id="a", name="A", kind="x")
        with pytest.raises(ValidationError, match="duplicate node ids"):
            SystemGraph(name="x", domain="x", nodes=[node, node])

    def test_dependency_is_capped(self):
        nodes = [Node(id=i, name=i, kind="x") for i in "abc"]
        edges = [Edge(source=s, target="c", dependency=0.9) for s in "ab"]
        system = SystemGraph(name="x", domain="x", nodes=nodes, edges=edges).compile()
        assert system.dependency[:, 2].sum() == pytest.approx(0.95)


class TestMonteCarlo:
    def test_matches_closed_form_on_one_edge(self):
        """a is down for good and b fails with probability 0.2 per step, without recovery."""
        graph = SystemGraph(
            name="pair", domain="x",
            nodes=[
                Node(id="a", name="A", kind="x", criticality=0, hazard=0, recovery=0),
                Node(id="b", name="B", kind="x", criticality=1, hazard=0, recovery=0),
            ],
            edges=[Edge(source="a", target="b", propagation=0.2)],
        )  # fmt: skip
        horizon = 6
        (result,) = simulator(graph, [1, 0], horizon=horizon).evaluate([[]], 20_000)
        expected = np.mean([1 - 0.8**t for t in range(1, horizon + 1)])
        assert result.risk == pytest.approx(expected, abs=0.01)

    def test_isolating_the_source_stops_the_cascade(self, chain):
        sim = simulator(chain, [1, 0, 0])
        waiting, isolated = sim.evaluate([[], [act("isolate", "a")]], 2000)
        assert isolated.risk < waiting.risk * 0.7

    def test_results_do_not_depend_on_batching(self, chain):
        plans = [[], [act("harden", "b")], [act("isolate", "b")]]
        together = simulator(chain, [1, 0, 0]).evaluate(plans, 256)
        alone = [simulator(chain, [1, 0, 0]).evaluate([p], 256)[0] for p in plans]
        assert [r.objective for r in together] == pytest.approx([r.objective for r in alone])

    def test_channels_are_independent(self, chain):
        sim = simulator(chain, [0.5, 0.5, 0])
        assert sim.evaluate([[]], 128)[0] != sim.evaluate([[]], 128, "other")[0]

    def test_cost_enters_the_objective(self, chain):
        sim = simulator(chain, [0, 0, 0])  # nothing can fail, so only cost remains
        waiting, inspected = sim.evaluate([[], [act("inspect", "a")]], 128)
        assert waiting.objective == pytest.approx(0)
        assert inspected.objective == pytest.approx(0.15 * 0.5 / 20)

    def test_outcome_share_scales_outcomes_but_not_cost(self, chain):
        plan = [act("isolate", "a")]
        full, half = (
            simulator(chain, [1, 0, 0], outcome_share=s).evaluate([plan], 256)[0]
            for s in (1.0, 0.5)
        )
        cost = 0.15 * full.cost / 20
        assert half.loss_mean - cost == pytest.approx((full.loss_mean - cost) / 2, rel=1e-4)

    def test_counts_rollouts_and_caches(self, chain):
        sim = simulator(chain, [1, 0, 0])
        sim.evaluate([[], []], 128)
        sim.evaluate([[]], 128)
        assert sim.rollouts == 128


class TestInterventions:
    def test_hardening_persists_and_isolation_expires(self, chain):
        system = chain.compile()
        plan = [act("harden", "a"), act("isolate", "b")]
        effects = PlanEffects(system, [plan], Persistent.none(3), epoch_len=4)
        assert effects.at(0).flow[0, 1] < 1
        assert effects.at(4).flow[0, 1] == 1
        assert effects.at(4).hazard[0, 0] < 1
        assert effects.at(0).service[0, 0] < 1
        assert effects.at(2).service[0, 0] == 1

    def test_buffer_delays_the_impact_of_an_outage(self):
        def service_after(buffer: float) -> float:
            nodes = [
                Node(id="s", name="S", kind="x", hazard=0, recovery=0),
                Node(id="d", name="D", kind="x", hazard=0, recovery=0, buffer=buffer),
            ]
            graph = SystemGraph(
                name="x", domain="x", nodes=nodes,
                edges=[Edge(source="s", target="d", dependency=0.8)],
            )  # fmt: skip
            world = World(
                graph, initial_failures=["s"], shocks=[], steps=4, epoch_len=4,
                uncertainty=0, seed=0,
            )  # fmt: skip
            world.advance()
            return float(world.state.service[1])

        assert service_after(0) == pytest.approx(0.2)
        assert service_after(2) == pytest.approx(1.0)


class TestObservation:
    def test_perfect_sensors_reveal_the_state(self, mission_factory):
        mission = mission_factory(uncertainty=0.0)
        mission.world.advance()
        assert (mission.world.observe() == mission.world.state.failed).all()

    def test_estimate_is_exact_without_uncertainty(self, chain):
        truth = chain.compile()
        estimate, hidden = estimated_system(chain, truth, SensorModel.from_uncertainty(0), 1)
        assert hidden == []
        assert np.allclose(estimate.edge_hazard, truth.edge_hazard)

    def test_belief_moves_toward_evidence(self, chain):
        belief = BeliefFilter(chain.compile(), SensorModel.from_uncertainty(0.4))
        before = belief.p.copy()
        belief.update(np.array([1, 0, -1]), np.zeros(3, bool))
        assert belief.p[0] > before[0]
        assert belief.p[1] < before[1]
        assert belief.p[2] == before[2]

    def test_exact_reading_is_decisive(self, chain):
        belief = BeliefFilter(chain.compile(), SensorModel.from_uncertainty(1.0))
        belief.update(np.array([1, 0, 0]), np.array([True, True, False]))
        assert belief.p[0] > 0.99
        assert belief.p[1] < 0.001

    @pytest.mark.slow
    def test_belief_is_roughly_calibrated(self, mission_factory):
        """Among nodes believed failed with probability p, about p have failed."""
        beliefs, truths = [], []
        for seed in range(150):
            mission = mission_factory(seed=seed, uncertainty=0.4, environment="infrastructure")
            for _ in range(8):
                mission.filter.predict(mission.world.current_effects())
                mission.world.advance()
                mission._sense()
                beliefs.append(mission.filter.p.copy())
                truths.append(mission.world.state.failed.copy())
        p, y = np.concatenate(beliefs), np.concatenate(truths)
        assert p.mean() == pytest.approx(y.mean(), abs=0.05)
        assert y[p > 0.8].mean() > 0.7
        assert y[p < 0.1].mean() < 0.12


def test_cvar_is_the_mean_of_the_worst_tail():
    assert cvar(np.arange(1, 11, dtype=float), 0.8) == pytest.approx(9.5)


def test_streams_are_reproducible_and_distinct():
    assert stream(1, "a").random() == stream(1, "a").random()
    assert stream(1, "a").random() != stream(1, "b").random()
    assert stream(1, "a").random() != stream(2, "a").random()
