"""Causes of failure that are not on the map, and learning them from past incidents."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from adie.core.interventions import Action, Persistent, PlanEffects
from adie.core.mechanism import Mechanism
from adie.core.model import F32
from adie.runtime.mission import Mission, MissionConfig

sys.path.insert(0, str(Path(__file__).parents[2] / "research"))
import incidents
import wrong_simulator as study

CONFIG = MissionConfig(environment="infrastructure", uncertainty=0.4, seed=70_500)


@pytest.fixture(scope="module")
def mission() -> Mission:
    return Mission(CONFIG)


def effects(system, *actions):
    return PlanEffects(system, [list(actions)], Persistent.none(system.n), 6).at(0).reshape(0)


def test_each_cause_acts_where_it_should(mission):
    system = mission.world.system
    n, quiet = system.n, effects(system)
    cut = effects(system, Action(type="isolate", target=system.ids[0]))
    failed = np.zeros(n, F32)
    failed[0] = 1

    remote = study.true_cause("remote", 1, system, 1)
    source, target = np.argwhere(remote.links)[0]
    one = np.zeros(n, F32)
    one[source] = 1
    assert remote.hazard(one, quiet, np.zeros(0))[target] >= study.REMOTE_HAZARD

    storm = study.true_cause("storm", 1, system, 1)
    hit = storm.hazard(failed * 0, quiet, np.array([1, 0, 0], F32))
    assert np.array_equal(hit > 0, storm.members[0] > 0)

    rebound = study.true_cause("rebound", 1, system, 1)
    assert not rebound.hazard(failed, quiet, np.zeros(0)).any()
    pushed = rebound.hazard(failed, cut, np.zeros(0))
    assert np.array_equal(pushed > 0, study.neighbours(system)[0] > 0)


def test_expected_hazard_gives_the_average_failure_rate(mission):
    system, rng = mission.world.system, np.random.default_rng(0)
    storm = study.true_cause("storm", 3, system, 1)
    quiet, zero = effects(system), np.zeros((20_000, system.n), F32)
    strikes = storm.strikes(rng.random((20_000, storm.groups)))
    simulated = -np.expm1(-storm.hazard(zero, quiet, strikes)).mean(axis=0)
    expected = -np.expm1(-storm.expected(zero[0], quiet))
    assert np.allclose(simulated, expected, atol=0.01)


def test_no_cause_changes_nothing(mission):
    system, none = mission.world.system, Mechanism.none(mission.world.system.n)
    plain = Mission(CONFIG.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}))
    plain.start()
    same = study.mission(CONFIG, none, mission.estimate, none)
    assert same.loss == plain.result.loss
    assert not none.expected(np.ones(system.n, F32), effects(system)).any()


@pytest.mark.parametrize("error", ["storm", "remote", "rebound"])
def test_past_incidents_reveal_a_strong_cause(mission, error):
    system = mission.world.system
    truth = study.true_cause(error, 3 if error != "rebound" else 2, system, CONFIG.seed)
    data = incidents.past_incidents(CONFIG, truth)
    found, learned = incidents.learn(mission.estimate, data, list(incidents.FAMILIES))
    assert found == error
    if error == "remote":
        real, guess = truth.links > 0, learned.links > 0.1
        assert (real & guess).sum() > 0.5 * guess.sum()
    if error == "rebound":
        assert learned.rebound.max() == pytest.approx(truth.rebound.max(), rel=0.6)


def test_nothing_is_found_where_nothing_is_missing(mission):
    none = Mechanism.none(mission.world.system.n)
    data = incidents.past_incidents(CONFIG, none)
    assert incidents.learn(mission.estimate, data, list(incidents.FAMILIES))[0] == "none"
