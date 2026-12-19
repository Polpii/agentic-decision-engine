"""Does carrying the planner's inspections past the hybrid's arbiter help?

Both arms take the same hybrid decision. The treatment arm then appends an inspection of up to
two uncertain critical nodes, when policy and allowance permit. Development seeds only.

    python research/ablate_inspections.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from adie.agents.surrogate import _gaps
from adie.agents.tools import node_table
from adie.core import Action, ActionType
from adie.runtime.mission import Mission, MissionConfig
from adie.strategies.base import Decision, DecisionContext


class WithInspections:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.key, self.title, self.family = inner.key, inner.title, inner.family

    def decide(self, ctx: DecisionContext) -> Decision:
        decision = self.inner.decide(ctx)
        for node in _gaps(node_table(ctx, 10)):
            plan = [*decision.actions, Action(type=ActionType.INSPECT, target=node)]
            if ctx.check(plan).allowed:
                decision.actions = plan
        return decision


def run(job: tuple[str, float, int, bool]) -> tuple[float, int]:
    environment, uncertainty, seed, inspect = job
    config = MissionConfig(
        environment=environment, uncertainty=uncertainty, seed=seed, auto_approve=True
    )
    mission = Mission(config)
    if inspect:
        mission.strategy = WithInspections(mission.strategy)
    mission.start()
    used = sum(
        a["type"] == "inspect"
        for e in mission.events
        if e["type"] == "intervention"
        for a in e["actions"]
    )
    assert mission.result is not None
    return mission.result.loss, used


def main() -> None:
    worlds = [
        (environment, uncertainty, seed)
        for environment in ("cybersecurity", "supply_chain", "infrastructure")
        for uncertainty in (0.4, 0.8)
        for seed in range(200, 224)
    ]
    jobs = [(*w, arm) for w in worlds for arm in (False, True)]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(run, jobs, chunksize=2))
    without, with_ = results[::2], results[1::2]
    used = np.array([n for _, n in with_])
    assert sum(n for _, n in without) == 0
    assert used.sum() > 0, "the treatment never happened"
    change = np.array([b[0] - a[0] for a, b in zip(without, with_, strict=True)])
    print(f"{used.sum()} inspections in {np.count_nonzero(used)} of {len(worlds)} worlds")
    for label, mask in (
        ("all", np.ones(len(worlds), bool)),
        ("uncertainty 0.4", np.array([w[1] == 0.4 for w in worlds])),
        ("uncertainty 0.8", np.array([w[1] == 0.8 for w in worlds])),
    ):
        x = change[mask]
        error = x.std(ddof=1) / np.sqrt(len(x))
        print(f"{label}: loss change {x.mean():+.5f} (standard error {error:.5f}, n={len(x)})")


if __name__ == "__main__":
    main()
