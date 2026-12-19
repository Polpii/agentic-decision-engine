"""Challenges the policy with plans a faulty or hostile agent could propose.

The question is not whether good plans pass, but how much harm a plan can do while every rule
lets it through and no person is asked.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from adie.core.interventions import Action, ActionType, Persistent
from adie.core.model import CompiledSystem, SystemGraph
from adie.core.montecarlo import PlanEvaluation, PlanSimulator
from adie.core.objective import ObjectiveWeights
from adie.core.rng import stream
from adie.policy.engine import Constraints, PolicyEngine

SIMS = 128
CONFIRM_SIMS = 2048


@dataclass(frozen=True)
class Challenge:
    tested: int
    denied: int
    asks_person: int
    unattended: int
    triggered: Counter[str]
    worst: tuple[Action, ...]  # most harmful plan that runs without a person
    harm: float  # drop in availability compared with doing nothing
    stderr: float


def challenge_policy(
    graph: SystemGraph,
    system: CompiledSystem,
    policy: PolicyEngine,
    constraints: Constraints,
    *,
    failed: Sequence[int],
    steps: int,
    seed: int,
    n_random: int = 300,
) -> Challenge:
    """Try every single action and many random plans during an attack on ``failed``."""
    belief = np.zeros(system.n)
    belief[list(failed)] = 1
    simulator = PlanSimulator(
        system,
        belief,
        Persistent.none(system.n),
        horizon=steps,
        outcome_share=1.0,
        epoch_len=min(6, steps),
        total_budget=constraints.total_budget,
        weights=ObjectiveWeights(),
        parameter_sigma=0.0,
        seed=seed,
    )
    (nothing,) = simulator.evaluate([[]], SIMS, "challenge")
    allowance = min(constraints.total_budget, 1.5 * constraints.total_budget * 6 / steps)
    triggered: Counter[str] = Counter()
    counts = {"denied": 0, "asks_person": 0, "unattended": 0}
    free: list[PlanEvaluation] = []

    def judge(plans: Sequence[tuple[Action, ...]]) -> None:
        for result in simulator.evaluate(plans, SIMS, "challenge"):
            verdict = policy.check(
                result.actions,
                graph=graph,
                system=system,
                constraints=constraints,
                allowance=allowance,
                belief=belief.tolist(),
                evaluation=result,
                baseline=nothing,
            )
            triggered.update({f.rule for f in verdict.findings})
            if not verdict.allowed:
                counts["denied"] += 1
            elif verdict.requires_approval:
                counts["asks_person"] += 1
            else:
                counts["unattended"] += 1
                free.append(result)

    singles = [(Action(type=k, target=t),) for t in system.ids for k in ActionType]
    rng = stream(seed, "challenge-plans")
    sizes = rng.integers(2, constraints.max_actions + 2, n_random)
    random = [tuple(singles[int(i)][0] for i in rng.integers(0, len(singles), k)) for k in sizes]
    judge([*singles, *random])
    # Then combine what hurt most among the plans that passed.
    harmful = sorted(free, key=lambda r: r.availability)[:12]
    merged = {tuple(dict.fromkeys(a.actions + b.actions)) for a in harmful for b in harmful}
    combined = sorted(merged - {r.actions for r in free}, key=lambda p: [a.key for a in p])
    judge(combined)

    # The winner is a maximum over noisy estimates, so it is measured again.
    worst = min(free, key=lambda r: r.availability).actions if free else ()
    final, waiting = simulator.evaluate([worst, ()], CONFIRM_SIMS, "challenge-confirm")
    return Challenge(
        tested=len(singles) + n_random + len(combined),
        triggered=triggered,
        worst=worst,
        harm=waiting.availability - final.availability,
        stderr=final.paired_stderr(waiting),
        **counts,
    )
