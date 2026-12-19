from __future__ import annotations

import pytest

from adie.environments import ENVIRONMENTS
from adie.policy import Constraints
from adie.runtime.mission import MissionConfig
from adie.strategies.classical import cross_entropy_plan, greedy_plan, milp_plan
from adie.strategies.registry import STRATEGIES, build_strategy


@pytest.mark.parametrize("environment", ENVIRONMENTS)
@pytest.mark.parametrize("size", [14, 33, 80])
def test_scenarios_have_the_requested_size_and_are_reproducible(environment, size):
    first, second = (
        ENVIRONMENTS[environment].generate(size=size, steps=24, seed=5) for _ in range(2)
    )
    assert len(first.graph.nodes) == size
    assert first == second
    assert first.initial_failures
    assert first != ENVIRONMENTS[environment].generate(size=size, steps=24, seed=6)


@pytest.mark.parametrize("solver", [greedy_plan, milp_plan, cross_entropy_plan])
def test_optimisers_stay_feasible_and_never_do_worse_than_waiting(context, solver):
    plan = solver(context)
    (waiting,) = context.simulator.evaluate([[]], plan.n_sims)
    assert context.fits(plan.actions)
    if solver is not milp_plan:  # integer programming ignores interactions by design
        assert plan.objective <= waiting.objective


@pytest.mark.parametrize("solver", [greedy_plan, milp_plan, cross_entropy_plan])
def test_optimisers_respect_operator_limits(context, solver):
    context.constraints = Constraints(max_actions=1, max_isolations=0)
    plan = solver(context)
    assert len(plan.actions) <= 1
    assert all(a.type != "isolate" for a in plan.actions)


@pytest.mark.parametrize("solver", [greedy_plan, milp_plan, cross_entropy_plan])
def test_optimisers_cope_with_an_empty_budget(context, solver):
    context.allowance = 0.0
    assert solver(context).actions == ()


@pytest.mark.parametrize("key", STRATEGIES)
def test_every_strategy_decides_within_the_known_system(context, key):
    decision = build_strategy(key, "surrogate").decide(context)
    assert all(a.target in context.system.index for a in decision.actions)
    assert decision.rationale
    assert decision.usage.llm_calls == 0


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError, match="unknown strategy"):
        build_strategy("magic", "surrogate")
    with pytest.raises(ValueError, match="unknown strategy"):
        MissionConfig(strategy="magic")
