"""Fact sheets, dated evidence and the value of a report."""

import numpy as np
import pytest

from adie.core.interventions import Action
from adie.runtime.mission import MissionConfig
from adie.training.reports import Claim, decisions, sheets, true_claims


def points(seed=40_900):
    return list(decisions(MissionConfig(seed=seed, size=20, steps=12)))


def test_without_claims_the_replay_gives_the_belief_of_the_mission():
    for point in decisions(MissionConfig(seed=40_900, size=20, steps=12)):
        np.testing.assert_allclose(point.belief([]), point.mission.filter.p, atol=1e-5)


def test_a_claim_moves_belief_and_a_repeated_one_counts_once():
    point = points()[1]
    node = point.context.system.ids[int(np.argmin(np.abs(point.belief([]) - 0.1)))]
    i, now = point.context.system.index[node], point.context.step
    usual = point.belief([])[i]
    claim = Claim(source="a", node=node, status="failed", step=now)
    once = point.belief([claim])[i]
    assert once > usual
    assert point.belief([claim, claim])[i] == once
    assert point.belief([claim, claim.model_copy(update={"source": "b"})])[i] > once
    retracted = claim.model_copy(update={"status": "healthy"})
    assert point.belief([claim, retracted])[i] < usual
    assert point.belief([claim.model_copy(update={"basis": "hearsay"})])[i] < once
    old = point.belief([claim.model_copy(update={"step": now - 4})])[i]
    assert usual < old < once
    ignored = [
        Claim(node="no-such-node", status="failed"),
        Claim(node=node, status="failed", step=99),
    ]
    np.testing.assert_array_equal(point.belief(ignored), point.belief([]))


def test_knowing_the_state_helps_and_judging_changes_nothing():
    for point in decisions(MissionConfig(seed=40_901, uncertainty=0.7)):
        before = point.mission.filter.p.copy()
        informed = point.plan(np.clip(point.path[-1], 1e-4, 1 - 1e-4))
        wait, usual, best = point.losses([[], point.plan(point.belief([])), informed])
        assert best <= min(wait, usual) + 0.01
        np.testing.assert_array_equal(point.mission.filter.p, before)
        assert all(isinstance(a, Action) for a in informed)
        break


def test_sheets_are_reproducible_and_state_what_the_author_knows():
    config = MissionConfig(seed=40_902)
    seen = [(p, sheets(p, "development")) for p in decisions(config)]
    assert [s for _, s in seen] == [sheets(p, "development") for p in decisions(config)]
    facts = 0
    for point, reports in seen:
        assert 1 <= len(reports) <= 3
        assert len(true_claims(reports)) == sum(len(r["facts"]) for r in reports)
        for fact in (f for r in reports for f in r["facts"] if f["step"] is not None):
            facts += 1
            failed = point.path[fact["step"]][point.context.system.index[fact["node"]]] > 0
            assert (fact["status"] == "failed") == (failed != fact["author_wrong"])
    assert facts > 0
    with pytest.raises(ValueError, match="does not belong"):
        sheets(seen[0][0], "judge")
