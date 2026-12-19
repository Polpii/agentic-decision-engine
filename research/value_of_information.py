"""What could a better reasoner, or more information, add to the engine?

Each part compares variants on the same worlds and writes one row per mission:

* ``planner``   greedy search with near-ideal inference, against the usual belief
* ``facts``     the true state of some nodes given before every decision, as by a perfect reader
* ``reports``   the same from realistic reports, whose authors are sometimes wrong. Scored decision
                by decision, as if nothing were done later, which overstates the value
* ``operator``  two questions to an operator, or two inspections, before every decision

Usage: python research/value_of_information.py PART [SEEDS]
"""

from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from questions import rank_questions
from scipy.stats import t as student

from adie.agents.tools import node_table
from adie.core.interventions import Action
from adie.core.rng import stream
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import Mission, MissionConfig, run_mission
from adie.strategies.base import Decision
from adie.strategies.classical import greedy_plan
from adie.training.dataset import restrict
from adie.training.episodes import play
from adie.training.reports import Claim, decisions, sheets, true_claims

OUT = Path(__file__).parents[1] / "results" / "value-study"
#: Part: first seed, number of seeds, reference variant.
PARTS = {
    "planner": (1104, 20, "greedy"),
    "facts": (1204, 40, "none"),
    "reports": (40_005, 20, "none"),
    "operator": (45_000, 40, "none"),
}
#: How nodes are chosen, how many, and how often the author is wrong.
FACTS = {
    "failed3": ("failed", 3, 0.0),
    "random8": ("random", 8, 0.0),
    "uncertain8": ("uncertain", 8, 0.0),
    "failed6_wrong20": ("failed", 6, 0.2),
    "all32": ("random", 32, 0.0),
}
NO_ANSWER, WRONG_ANSWER = 0.20, 0.05


def posterior(p: np.ndarray, node: int, failed: bool, error: float) -> None:
    """Update one belief in place with a statement that is wrong with probability ``error``."""
    e = max(error, 1e-4)
    if_failed, if_healthy = (1 - e, e) if failed else (e, 1 - e)
    p[node] = p[node] * if_failed / (p[node] * if_failed + (1 - p[node]) * if_healthy)


def ranking(how: str, failed: np.ndarray, belief: np.ndarray, tie: np.ndarray) -> np.ndarray:
    score = {
        "random": tie,
        "failed": 2.0 * failed + tie,
        "uncertain": -np.abs(belief - 0.5) + 1e-6 * tie,
    }[how]
    return np.argsort(-score)


class Informed(Mission):
    """A greedy mission that receives facts or answers before every decision."""

    variant = "none"

    def build_context(self):  # type: ignore[no-untyped-def]
        context = super().build_context()
        n, seed = context.system.n, self.config.seed
        failed, p = self.world.state.failed > 0, self.filter.p.copy()
        if self.variant in FACTS:
            how, count, error = FACTS[self.variant]
            rng = stream(seed, "report", self.epoch)
            tie, wrong = rng.random(n), rng.random(n) < error
            for i in ranking(how, failed, p, tie)[:count]:
                posterior(p, i, failed[i] != wrong[i], error)
        elif self.variant == "ask":
            rng = stream(seed, "answers", context.step)
            silent, wrong = rng.random(n) < NO_ANSWER, rng.random(n) < WRONG_ANSWER
            for question in rank_questions(context)[:2]:
                i = context.system.index[question.node]
                if not silent[i]:
                    posterior(p, i, failed[i] != wrong[i], WRONG_ANSWER)
        else:
            return context
        self.filter.p = p
        return super().build_context()


class Inspector:
    """Greedy search, plus an inspection of the two nodes most worth knowing."""

    key, title, family, summary = "greedy_mc", "", "classical", ""

    def decide(self, ctx):  # type: ignore[no-untyped-def]
        plan = list(greedy_plan(ctx).actions)
        busy = {a.target for a in plan}
        for question in rank_questions(ctx, plan)[:2]:
            look = Action(type="inspect", target=question.node)
            if question.node not in busy and ctx.fits([*plan, look]):
                plan.append(look)
        return Decision(actions=plan, rationale="")


def mission_loss(config: MissionConfig, variant: str) -> float:
    mission = Informed(config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}))
    mission.variant = variant
    if variant == "inspect":
        mission.strategy = Inspector()
    mission.start()
    return mission.result.loss


def planner(config: MissionConfig) -> dict[str, float]:
    def loss(strategy: str) -> float:
        return run_mission(config.model_copy(update={"strategy": strategy})).result.loss

    def near_ideal(limited: bool) -> float:
        def act(moment):  # type: ignore[no-untyped-def]
            context = moment.informed()
            if limited:
                shown = frozenset(row["node"] for row in node_table(moment.context, 20))
                context = restrict(context, shown)
            return list(greedy_plan(context).actions)

        for moment in play(config, act):
            last = moment.mission
        return last.result.loss

    return {
        "waiting": loss("noop"),
        "greedy": loss("greedy_mc"),
        "near_ideal": near_ideal(False),
        "near_ideal_20_nodes": near_ideal(True),
        "clairvoyant": loss("clairvoyant"),
    }


def facts(config: MissionConfig) -> dict[str, float]:
    return {v: mission_loss(config, v) for v in ("none", *FACTS)}


def operator(config: MissionConfig) -> dict[str, float]:
    return {v: mission_loss(config, v) for v in ("none", "ask", "inspect")}


def reports(config: MissionConfig) -> dict[str, float]:
    total: dict[str, float] = {}
    for point in decisions(config):
        ids, now = point.context.system.ids, point.context.step
        failed, usual = point.path[-1] > 0, point.belief([])
        claims = true_claims(sheets(point, "development"))
        corrected = [
            Claim(
                source=str(k),
                node=c.node,
                status="failed"
                if point.path[now if c.step is None else c.step][ids.index(c.node)]
                else "healthy",
                step=c.step,
            )
            for k, c in enumerate(claims)
        ]
        rng = stream(config.seed, "sens", now)
        tie, lucky = rng.random(len(ids)), rng.random(len(ids))

        def three(error: float) -> np.ndarray:
            p = usual.copy()  # noqa: B023  (called at once, below)
            for i in ranking("failed", failed, usual, tie)[:3]:  # noqa: B023
                posterior(p, i, failed[i] != (lucky[i] < error), error)  # noqa: B023
            return p

        beliefs = {
            "none": usual,
            "reports": point.belief(claims),
            "reports_authors_never_wrong": point.belief(corrected),
            "failed3": three(0.0),
            "failed3_wrong5": three(0.05),
            "failed3_wrong25": three(0.25),
            "true_state": np.clip(point.path[-1], 1e-4, 1 - 1e-4),
        }
        losses = point.losses([point.plan(b) for b in beliefs.values()])
        for name, loss in zip(beliefs, losses, strict=True):
            total[name] = total.get(name, 0.0) + float(loss)
    return total


def run(job: tuple[str, str, float, int]) -> dict[str, object]:
    part, environment, uncertainty, seed = job
    config = MissionConfig(environment=environment, uncertainty=uncertainty, seed=seed)
    key = {"environment": environment, "uncertainty": uncertainty, "seed": seed}
    return key | {k: round(v, 6) for k, v in globals()[part](config).items()}


def summary(rows: list[dict], reference: str, confidence: float = 0.95) -> list[str]:  # type: ignore[type-arg]
    """Paired differences, averaged per (environment, seed) because levels share a world."""
    out = []
    for variant in [k for k in rows[0] if k not in ("environment", "uncertainty", "seed")]:
        units: dict[tuple[str, str], list[float]] = {}
        for r in rows:
            gap = float(r[variant]) - float(r[reference])
            units.setdefault((str(r["environment"]), str(r["seed"])), []).append(gap)
        x = np.array([np.mean(v) for v in units.values()])
        half = student.ppf((1 + confidence) / 2, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
        mean = np.mean([float(r[variant]) for r in rows])
        out.append(f"{variant:28} {mean:.4f}   {x.mean():+.4f} ± {half:.4f}   n={len(x)}")
    return out


def main(part: str, seeds: int | None = None) -> None:
    first, count, reference = PARTS[part]
    jobs = [
        (part, e, u, first + k)
        for k in range(seeds or count)
        for e in ENVIRONMENTS
        for u in (0.1, 0.4, 0.7)
    ]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        rows = list(pool.map(run, jobs))
    if seeds is None:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{part}: mean loss, difference with {reference!r}, 95% interval, units")
    print("\n".join(summary(rows, reference)))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
