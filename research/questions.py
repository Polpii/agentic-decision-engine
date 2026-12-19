"""Which nodes to ask the operator about before deciding.

Sensors leave some nodes unclear, and a person can often find out. The value of an answer is what
it would change: it is estimated from one batch of simulated futures, by comparing the best plan
overall with the best plan among the futures where the node has failed, and where it has not.

Kept for ``value_of_information.py``. Over whole missions the gain was too small to ship.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adie.core.interventions import Action
from adie.strategies.base import DecisionContext
from adie.strategies.classical import greedy_plan, node_scores, screen

QUESTION_SIMS = 768
#: Nodes considered, after a quick ranking by uncertainty and by what depends on them.
SHORTLIST = 10
#: Below this many futures in which the answer is yes (or no), the estimate is too noisy.
MIN_FUTURES = 12


@dataclass(frozen=True)
class Question:
    node: str
    probability: float
    value: float  # expected reduction of the loss if the true state were known


def stakes(ctx: DecisionContext) -> np.ndarray:
    """Uncertainty of each node times the criticality exposed around it."""
    exposure = node_scores(ctx) / np.maximum(ctx.belief, 1e-9)
    scores: np.ndarray = ctx.belief * (1 - ctx.belief) * exposure
    return scores


def rank_questions(ctx: DecisionContext, plan: list[Action] | None = None) -> list[Question]:
    """Nodes worth asking about, most valuable first. ``plan`` is the plan without answers."""
    base = list(greedy_plan(ctx).actions) if plan is None else plan
    shortlist = np.argsort(-stakes(ctx), kind="stable")[:SHORTLIST]
    plans: list[list[Action]] = [[], base, *([a for a in base if a is not b] for b in base)]
    _, singles = screen(ctx)
    for i in shortlist:
        options = [e.actions[0] for e in singles if e.actions[0].target == ctx.system.ids[i]]
        for action in options[:2]:
            rest = [a for a in base if a.target != action.target]
            # Make room for the new action by giving up the last ones.
            while rest and not ctx.fits([action, *rest]):
                rest.pop()
            if ctx.fits([action, *rest]):
                plans.append([action, *rest])
    tail = ctx.simulator.weights.tail
    results = ctx.simulator.evaluate(plans, QUESTION_SIMS, "questions")
    losses = np.stack([r.samples for r in results])
    uniforms, _, _ = ctx.simulator._draws(QUESTION_SIMS, "questions")
    start = (uniforms < ctx.simulator.belief).reshape(QUESTION_SIMS, ctx.system.n)

    def best(rows: np.ndarray) -> float:
        worst = np.sort(rows, axis=1)[:, -max(1, rows.shape[1] // 10) :].mean(axis=1)
        return float(((1 - tail) * rows.mean(axis=1) + tail * worst).min())

    chosen = int(np.argmin([r.objective for r in results]))
    out = []
    for i in shortlist:
        failed = start[:, i]
        share = float(failed.mean())
        if min(failed.sum(), (~failed).sum()) < MIN_FUTURES:
            continue
        value = 0.0
        for group, weight in ((failed, share), (~failed, 1 - share)):
            value += weight * (best(losses[[chosen]][:, group]) - best(losses[:, group]))
        out.append(Question(ctx.system.ids[i], float(ctx.belief[i]), value))
    return sorted(out, key=lambda q: -q.value)
