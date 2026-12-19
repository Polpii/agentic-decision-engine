"""Classical decision strategies: no language model, no agent."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from adie.core.interventions import Action, ActionType, action_cost
from adie.core.montecarlo import PlanEvaluation
from adie.core.rng import stream
from adie.strategies.base import Decision, DecisionContext, describe

SCREEN_SIMS = 96
REFINE_SIMS = 192


def screen(
    ctx: DecisionContext, nodes: Sequence[str] | None = None
) -> tuple[PlanEvaluation, list[PlanEvaluation]]:
    """Evaluate doing nothing and every single candidate action, best first.

    Inspections are left out: the simulator cannot value information.
    """
    baseline, *singles = ctx.simulator.evaluate(
        [[], *([a] for a in ctx.candidates(nodes) if a.type is not ActionType.INSPECT)], SCREEN_SIMS
    )
    return baseline, sorted(singles, key=lambda e: e.objective)


def node_scores(ctx: DecisionContext) -> np.ndarray:
    """Failure belief times the criticality exposed within two hops downstream."""
    reach = -np.expm1(-ctx.system.edge_hazard) + ctx.system.dependency
    exposure = ctx.system.criticality + reach @ ctx.system.criticality
    exposure = exposure + 0.5 * (reach @ (reach @ ctx.system.criticality))
    return ctx.belief * exposure


def greedy_plan(ctx: DecisionContext, shortlist: int = 12) -> PlanEvaluation:
    """Add the best action until the simulated objective stops improving."""
    _, singles = screen(ctx)
    pool = [e.actions[0] for e in singles[:shortlist]]
    (best,) = ctx.simulator.evaluate([[]], REFINE_SIMS)
    while True:
        used = {a.target for a in best.actions}
        options = [[*best.actions, a] for a in pool if a.target not in used]
        options = [plan for plan in options if ctx.fits(plan)]
        if not options:
            return best
        challenger = min(ctx.simulator.evaluate(options, REFINE_SIMS), key=lambda e: e.objective)
        if challenger.objective >= best.objective:
            return best
        best = challenger


def milp_plan(ctx: DecisionContext) -> PlanEvaluation:
    """Exact knapsack on individually simulated gains. It ignores interactions."""
    baseline, singles = screen(ctx)
    useful = [e for e in singles if e.objective < baseline.objective]
    if not useful:
        return ctx.simulator.evaluate([[]], REFINE_SIMS)[0]
    actions = [e.actions[0] for e in useful]
    gains = np.array([baseline.objective - e.objective for e in useful])
    rows: list[np.ndarray] = [
        np.array([action_cost(ctx.system, a) for a in actions]),
        np.ones(len(actions)),
        np.array([float(a.type is ActionType.ISOLATE) for a in actions]),
    ]
    limits = [ctx.allowance, ctx.constraints.max_actions, ctx.constraints.max_isolations]
    for target in {a.target for a in actions}:
        rows.append(np.array([float(a.target == target) for a in actions]))
        limits.append(1)
    groups = {n.id: n.group for n in ctx.graph.nodes}
    for group in {g for g in groups.values() if g}:
        size = sum(g == group for g in groups.values())
        row = [float(a.type is ActionType.ISOLATE and groups[a.target] == group) for a in actions]
        if size > 1 and any(row):
            rows.append(np.array(row))
            limits.append(size // 2)
    solution = milp(
        -gains,
        constraints=LinearConstraint(np.vstack(rows), ub=np.array(limits, float)),
        integrality=np.ones(len(actions)),
        bounds=Bounds(0, 1),
    )
    chosen = (
        []
        if solution.x is None
        else [a for a, x in zip(actions, solution.x, strict=True) if x > 0.5]
    )
    return ctx.simulator.evaluate([chosen], REFINE_SIMS)[0]


def cross_entropy_plan(
    ctx: DecisionContext, generations: int = 6, population: int = 48, elite: int = 8
) -> PlanEvaluation:
    """Stochastic search over whole plans, so it can exploit interactions between actions."""
    _, singles = screen(ctx)
    pool = [e.actions[0] for e in singles[:20]]
    (best,) = ctx.simulator.evaluate([[]], REFINE_SIMS)
    if not pool:
        return best
    rng = stream(ctx.seed, "cem", ctx.epoch)
    p = np.full(len(pool), min(0.5, 2.0 / len(pool)))
    for _ in range(generations):
        plans = [plan for _ in range(population) if (plan := _sample(ctx, pool, p, rng))]
        if not plans:
            break
        ranked = sorted(ctx.simulator.evaluate(plans, SCREEN_SIMS), key=lambda e: e.objective)
        top = ranked[:elite]
        frequency = np.mean([[a in e.actions for a in pool] for e in top], axis=0)
        p = np.clip(0.3 * p + 0.7 * frequency, 0.02, 0.95)
        finalists = ctx.simulator.evaluate([e.actions for e in top[:3]], REFINE_SIMS)
        best = min([best, *finalists], key=lambda e: e.objective)
    return best


def _sample(
    ctx: DecisionContext, pool: list[Action], p: np.ndarray, rng: np.random.Generator
) -> list[Action]:
    plan: list[Action] = []
    for i in rng.permutation(len(pool)):
        if (
            rng.random() < p[i]
            and all(a.target != pool[i].target for a in plan)
            and ctx.fits([*plan, pool[i]])
        ):
            plan.append(pool[i])
    return plan


class NoOp:
    key, title, family = "noop", "No intervention", "baseline"
    summary = "Lets the cascade run. Reference for risk reduction."

    def decide(self, ctx: DecisionContext) -> Decision:
        return Decision(actions=[], rationale="Baseline: never intervenes.")


class RuleBased:
    key, title, family = "rule_based", "Runbook rules", "classical"
    summary = "Fixed runbook: rank nodes by failure belief and downstream exposure, no simulation."

    def decide(self, ctx: DecisionContext) -> Decision:
        scores = node_scores(ctx)
        allowed = {a.key for a in ctx.candidates()}
        plan: list[Action] = []
        for i in np.argsort(-scores, kind="stable")[:8]:
            node, p = ctx.system.ids[i], float(ctx.belief[i])
            if p >= 0.5:
                order = [ActionType.RESTORE, ActionType.ISOLATE]
                if ctx.system.criticality[i] < 0.5:
                    order.reverse()
            elif p >= 0.15:
                order = [ActionType.HARDEN]
            else:
                continue
            for kind in order:
                action = Action(type=kind, target=node)
                if action.key in allowed and ctx.fits([*plan, action]):
                    plan.append(action)
                    break
        return Decision(
            actions=plan,
            rationale="Runbook: recover or isolate likely failures, harden exposed nodes.",
        )


class _Simulated:
    """Shared shape of the simulation-based optimisers."""

    family = "classical"

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        raise NotImplementedError

    def decide(self, ctx: DecisionContext) -> Decision:
        best = self.plan(ctx)
        (baseline,) = ctx.simulator.evaluate([[]], best.n_sims)
        return Decision(
            actions=list(best.actions),
            rationale=describe(ctx, best, baseline),
            diagnostics={"objective": best.objective, "baseline": baseline.objective},
        )


class GreedyMonteCarlo(_Simulated):
    key, title = "greedy_mc", "Greedy Monte Carlo"
    summary = "Adds the action with the best simulated gain until nothing helps."

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        return greedy_plan(ctx)


class MixedInteger(_Simulated):
    key, title = "milp", "Integer programming"
    summary = "Exact knapsack over simulated single-action gains. Ignores interactions."

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        return milp_plan(ctx)


class CrossEntropy(_Simulated):
    key, title = "cem", "Cross-entropy search"
    summary = "Stochastic search over whole plans. Captures interactions, uses more rollouts."

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        return cross_entropy_plan(ctx)


class Clairvoyant(_Simulated):
    """Greedy planning on the true state and parameters. The runtime hands it a privileged
    context, so it is a yardstick for the price of uncertainty and not a deployable strategy."""

    key, title, family = "clairvoyant", "Clairvoyant reference", "reference"
    summary = "Greedy Monte Carlo given the true state and parameters. Not deployable."

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        return greedy_plan(ctx)
