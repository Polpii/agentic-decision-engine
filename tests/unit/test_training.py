"""Posterior worlds and labelled decisions."""

import json

import numpy as np
import pytest

from adie.agents.schemas import PlanProposal
from adie.core.dynamics import State, step
from adie.core.interventions import Action
from adie.core.model import F32
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import Mission, MissionConfig
from adie.strategies.classical import greedy_plan
from adie.training.dataset import RESERVED, SPLITS, examples
from adie.training.episodes import play
from adie.training.posterior import Worlds, knock_out


def config(**changes):
    base = {"environment": "supply_chain", "size": 20, "steps": 12, "seed": 11, "uncertainty": 0.4}
    return MissionConfig(**(base | changes))


@pytest.mark.parametrize("environment", list(ENVIRONMENTS))
def test_a_hypothesis_equal_to_the_truth_follows_the_true_world(environment):
    cfg = config(environment=environment, size=32, steps=24)
    mission = Mission(cfg)
    world, system = mission.world, mission.world.system
    target = np.zeros((1, len(world.shocks), system.n), bool)
    for k, shock in enumerate(world.shocks):
        target[0, k, [system.index[i] for i in shock.targets]] = True
    truth = Worlds(
        hazard=system.hazard[None, None],
        edge_hazard=system.edge_hazard[None],
        dependency=system.dependency[None],
        shock_step=np.array([[s.step for s in world.shocks]]),
        shock_target=target,
        hazard_factor=np.array([s.hazard_scale for s in world.shocks]),
        edge_factor=np.array([s.edge_scale for s in world.shocks]),
        state=State.initial(system, world.state.failed[None, None]),
    )
    world.intervene(greedy_plan(mission.build_context()).actions)
    state, compiled = truth.state, truth.system(system)
    for t in range(cfg.steps):
        hazard_scale, edge_scale = truth.scales(t)
        state = step(
            compiled,
            state,
            world.current_effects(),
            world._uniforms[t],
            hazard_scale=hazard_scale,
            edge_scale=edge_scale,
        )
        state = knock_out(compiled, state, truth.struck(t))
        world.advance()
        np.testing.assert_array_equal(state.failed[0, 0], world.state.failed)
        np.testing.assert_allclose(state.service[0, 0], world.state.service, atol=1e-5)


def test_the_truth_is_an_ordinary_draw_from_the_posterior():
    """Under correct inference, the bias is null and the belief beats the planner's."""
    posterior, planner, truth = [], [], []
    for environment in ENVIRONMENTS:
        for seed in range(6):
            for moment in play(config(environment=environment, seed=seed), lambda _: [], 1024):
                posterior.append(moment.posterior.failure_probability())
                planner.append(moment.context.belief)
                truth.append(moment.mission.world.state.failed.copy())
    p, q, x = (np.concatenate(v) for v in (posterior, planner, truth))
    assert abs(p.mean() - x.mean()) < 0.02
    assert ((p - x) ** 2).mean() < ((q - x) ** 2).mean()
    sure = p > 0.9
    assert x[sure].mean() > 0.9


def test_hypotheses_have_as_many_links_as_the_generator_creates():
    moment = next(play(config(uncertainty=1.0), lambda _: [], 256))
    n_true = (moment.mission.world.system.edge_hazard > 0).sum()
    assert moment.mission.hidden_edges
    assert (moment.mission.estimate.edge_hazard > 0).sum() < n_true
    links = (moment.posterior.worlds.edge_hazard > 0).sum(axis=(1, 2))
    assert set(links.tolist()) == {int(n_true)}
    assert (moment.posterior.worlds.dependency.sum(axis=1) <= F32(0.9501)).all()


def test_refreshing_parameters_keeps_the_histories():
    for moment in play(config(), lambda _: [Action(type="harden", target="factory-1")], 256):
        worlds = moment.posterior.worlds
        before = sorted(map(bytes, worlds.state.failed[:, 0].astype(np.int8)))
        moment.posterior.refresh()
        after = moment.posterior.worlds
        assert sorted(map(bytes, after.state.failed[:, 0].astype(np.int8))) == before
        assert len(np.unique(after.hazard[:, 0], axis=0)) > 200


def test_examples_are_valid_reproducible_and_explain_only_the_request():
    records = list(examples("cybersecurity", 0.4, 10_001, "train"))
    assert records == list(examples("cybersecurity", 0.4, 10_001, "train"))
    assert [r["step"] for r in records] == [0, 6, 12, 18]
    for r in records:
        json.dumps(r)
        assert [m["role"] for m in r["messages"]] == ["system", "user"]
        assert [t["function"]["name"] for t in r["tools"]] == ["submit_plan"]
        shown = {n["node"] for n in json.loads(r["messages"][1]["content"])["nodes"]}
        names = [c["source"] for c in r["candidates"]]
        assert names[0] == "wait"
        assert r["candidates"][0]["diff_to_wait"] == 0
        assert len(names) == 8
        for c in r["candidates"]:
            PlanProposal.model_validate(c["plan"])
            assert {a["target"] for a in c["plan"]["actions"]} <= shown
        assert all(np.isfinite(v) for v in r["features"].values())


def test_reserved_seeds_cannot_enter_the_dataset():
    for first, count in SPLITS.values():
        assert not set(RESERVED) & set(range(first, first + count))
    with pytest.raises(ValueError, match="does not belong"):
        next(examples("cybersecurity", 0.4, 5000, "train"))
