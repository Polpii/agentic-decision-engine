"""The power-flow world of the research studies: feedback from trips, and the self-check."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from adie.core.interventions import Effects
from adie.core.model import F32
from adie.runtime.mission import Mission

sys.path.insert(0, str(Path(__file__).parents[2] / "research"))
import power_grids
import self_check
from power import Power


@pytest.fixture(scope="module")
def ieee39():  # type: ignore[no-untyped-def]
    return Mission(power_grids.configuration("ieee39", 92_500)).world.system


def effects(n: int, shape: tuple[int, ...] = ()) -> Effects:
    one = np.ones((*shape, n), F32)
    return Effects(one, one, np.zeros_like(one), one, one)


def test_without_feedback_the_physics_adds_no_hazard(ieee39):  # type: ignore[no-untyped-def]
    power, n = Power.of("ieee39", ieee39), ieee39.n
    failed = np.eye(n, dtype=F32)
    assert not power.hazard(failed, effects(n), np.zeros(0, F32)).any()


def test_tripped_lines_raise_the_hazard_of_their_buses(ieee39):  # type: ignore[no-untyped-def]
    power, n = Power.of("ieee39", ieee39, feedback=0.1), ieee39.n
    hits = 0
    for i in range(n):
        out = np.eye(n, dtype=bool)[i : i + 1]
        _, tripped = power.cascade(out)
        hazard = power.hazard(out[0].astype(F32), effects(n), np.zeros(0, F32))
        ends = np.abs(power.grid.incidence[tripped[0]]).sum(axis=0)
        assert np.allclose(hazard, 0.1 * ends * ~out[0])
        assert hazard[i] == 0  # a bus out of the network is not damaged
        hits += bool(tripped.any())
    assert hits > 0  # losing some bus trips lines on this grid


def test_the_memo_gives_what_a_fresh_cascade_gives(ieee39):  # type: ignore[no-untyped-def]
    n = ieee39.n
    rng = np.random.default_rng(0)
    failed = (rng.random((3, 5, n)) < 0.1).astype(F32)
    fresh = Power.of("ieee39", ieee39, feedback=0.1)
    warm = Power.of("ieee39", ieee39, feedback=0.1)
    warm.served(failed[:1], effects(n, (1, 1)))  # fills part of the memo
    e = effects(n, (1, 1))
    assert np.array_equal(fresh.served(failed, e), warm.served(failed, e))
    assert np.array_equal(
        fresh.hazard(failed, e, np.zeros(0, F32)), warm.hazard(failed, e, np.zeros(0, F32))
    )


def test_the_forecast_of_doing_nothing_matches_the_simulator(ieee39):  # type: ignore[no-untyped-def]
    mission = Mission(power_grids.configuration("ieee39", 92_500))
    sim = mission.build_context().simulator
    failed, served = self_check.forecast(sim, [[]], sim.epoch_len)
    assert failed.shape == served.shape == (1, ieee39.n)
    risk, service, _ = sim._rollout([[]], 1024, "check")
    weight = sim.system.weight
    steps = sim.epoch_len
    assert float(failed[0] @ weight) == pytest.approx(float(risk[:steps].mean()), abs=0.03)
    assert float(served[0] @ weight) == pytest.approx(float(service[:steps].mean()), abs=0.03)
