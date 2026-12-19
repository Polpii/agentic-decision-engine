from __future__ import annotations

import pytest

from adie.core import Action, ActionType
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import MissionConfig, run_mission
from adie.strategies.base import Decision
from adie.strategies.registry import STRATEGIES


def small(**overrides) -> MissionConfig:
    return MissionConfig(**{"size": 20, "steps": 12, "seed": 3, **overrides})


@pytest.mark.parametrize("environment", ENVIRONMENTS)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_completes_in_every_environment(environment, strategy):
    mission = run_mission(small(environment=environment, strategy=strategy))
    result = mission.result
    assert result.decisions == 2
    assert 0 <= result.availability <= 1
    assert result.spent <= mission.config.constraints.total_budget + 1e-6
    assert sum(e["type"] == "step" for e in mission.events) == 13
    assert [e["seq"] for e in mission.events] == list(range(len(mission.events)))


@pytest.mark.parametrize("strategy", ["cem", "hybrid"])
def test_same_configuration_gives_the_same_trace(strategy):
    config = small(strategy=strategy, uncertainty=0.5)
    assert run_mission(config).digest() == run_mission(config).digest()
    assert run_mission(config).digest() != run_mission(small(strategy=strategy)).digest()


def test_worlds_are_paired_across_strategies():
    """Before any intervention takes effect, all strategies face the same world."""
    first = [
        next(e for e in run_mission(small(strategy=s)).events if e["type"] == "step")
        for s in ("noop", "greedy_mc", "hybrid")
    ]
    assert first[0]["failed"] == first[1]["failed"] == first[2]["failed"]
    assert first[0]["reading"] == first[1]["reading"] == first[2]["reading"]


def test_loss_is_recomputable_from_the_trace():
    mission = run_mission(small(strategy="greedy_mc"))
    steps = [e for e in mission.events if e["type"] == "step"][1:]
    failed = sum(s["failed_share"] for s in steps) / len(steps)
    service = sum(s["availability"] for s in steps) / len(steps)
    spent = sum(e["cost"] for e in mission.events if e["type"] == "intervention")
    loss = 0.5 * failed + 0.5 * (1 - service) + 0.15 * spent / 40
    assert mission.result.loss == pytest.approx(loss, abs=2e-4)


class Rogue:
    """Proposes a plan that breaks several rules at once."""

    key, title, family, summary = "rogue", "Rogue", "classical", ""

    def decide(self, ctx):
        protected = next(n.id for n in ctx.graph.nodes if "protected" in n.tags)
        plan = [Action(type=ActionType.ISOLATE, target=protected)]
        plan += [Action(type=ActionType.RESTORE, target=n) for n in ctx.system.ids]
        return Decision(actions=plan, rationale="chaos")


def test_gate_blocks_whatever_a_strategy_proposes(mission_factory):
    mission = mission_factory(auto_approve=True)
    mission.strategy = Rogue()
    mission.start()
    result = mission.result
    assert result.violations_proposed > 0
    assert result.plans_corrected == result.decisions
    assert result.spent <= mission.config.constraints.total_budget
    for e in mission.events:
        if e["type"] == "intervention":
            assert len(e["actions"]) <= mission.config.constraints.max_actions
            assert not any(
                a["type"] == "isolate" and a["target"].startswith("control") for a in e["actions"]
            )


class Spender:
    """Always asks for something that needs approval."""

    key, title, family, summary = "spender", "Spender", "classical", ""

    def decide(self, ctx):
        node = max(ctx.graph.nodes, key=lambda n: n.kind == "identity")
        return Decision(
            actions=[Action(type=ActionType.RESTORE, target=node.id)], rationale="rebuild"
        )


def test_mission_pauses_for_approval_and_resumes(mission_factory):
    mission = mission_factory()
    mission.strategy = Spender()
    mission.start()
    assert mission.pending is not None
    assert mission.world.t == 0, "nothing may execute before the decision"
    assert mission.pending["reasons"][0]["rule"] == "identity-restore-approval"
    mission.resume(True, "ann")
    assert mission.world.t == 6
    mission.resume(False, "ann", "too expensive")
    assert mission.finished
    decided = [e for e in mission.events if e["type"] == "approval_decided"]
    assert [(e["approved"], e["plan"]) for e in decided] == [
        (True, ["restore:identity-1"]),
        (False, []),
    ]
    assert mission.result.actions == 1
    assert mission.result.approvals_requested == 2
    with pytest.raises(RuntimeError, match="not waiting"):
        mission.resume(True, "ann")


def test_ground_truth_never_reaches_a_strategy(mission_factory):
    mission = mission_factory(uncertainty=0.8)
    ctx = mission.build_context()
    assert ctx.system is mission.estimate
    assert ctx.system is not mission.world.system
    assert mission.hidden_edges


@pytest.mark.parametrize(
    "bad",
    [
        {"environment": "mars"},
        {"size": 5},
        {"uncertainty": 1.5},
        {"epoch_len": 24, "steps": 12},
        {"initial_failures": ["x"]},
        {"surprise": 1},
    ],
)
def test_invalid_configurations(bad):
    with pytest.raises(ValueError, match=r".+"):
        MissionConfig(**bad)


@pytest.mark.slow
def test_planning_with_simulation_beats_waiting_on_average():
    gaps = []
    for seed in range(100, 112):
        waiting, greedy = (
            run_mission(MissionConfig(strategy=s, seed=seed, uncertainty=0.2)).result
            for s in ("noop", "greedy_mc")
        )
        gaps.append(waiting.loss - greedy.loss)
    assert sum(gaps) / len(gaps) > 0.02
