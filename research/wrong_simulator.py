"""What does it cost to plan with a simulator that leaves out a cause of failures?

The plan, the arms and the marks are in docs/wrong-simulator.md.

Usage: python research/wrong_simulator.py PART, where PART is a key of ``SEEDS``
"""

from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from incidents import FAMILIES, Fit, calibrated, learn, neighbours, past_incidents, search
from scipy.stats import t as student

from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem
from adie.core.rng import stream
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "wrong-simulator"
SEEDS = {
    "development": (70_000, 10),
    "judgement": (80_000, 40),
    "search-development": (70_100, 6),
    "search-judgement": (81_000, 40),
}
UNCERTAINTY = 0.4
#: Strength per error and level. The first two were set on development seeds.
LEVELS = {
    "storm": (0.006, 0.021, 0.09),  # chance per step that a group is struck
    "remote": (4, 14, 38),  # number of unmapped links
    "rebound": (0.05, 0.15, 0.4),  # hazard on each neighbour of an isolated node
}
STORM_IMPACT, GROUPS, GROUP_SIZE, REMOTE_HAZARD = 1.2, 3, 5, 0.25


def true_cause(error: str, level: int, system: CompiledSystem, seed: int) -> Mechanism:
    none, n = Mechanism.none(system.n), system.n
    if level == 0:
        return none
    strength, rng = LEVELS[error][level - 1], stream(seed, "cause", error)
    if error == "storm":
        order = rng.permutation(n)[: GROUPS * GROUP_SIZE].reshape(GROUPS, GROUP_SIZE)
        members = np.zeros((GROUPS, n), F32)
        np.put_along_axis(members, order, 1, axis=1)
        return replace(
            none,
            members=members,
            rate=np.full(GROUPS, strength, F32),
            impact=np.full(GROUPS, STORM_IMPACT, F32),
        )
    if error == "remote":
        free = np.argwhere((system.edge_hazard == 0) & ~np.eye(n, dtype=bool))
        links = np.zeros((n, n), F32)
        chosen = free[rng.permutation(len(free))[: int(strength)]]
        links[chosen[:, 0], chosen[:, 1]] = REMOTE_HAZARD
        return replace(none, links=links)
    return replace(none, rebound=F32(strength) * neighbours(system))


class Believer(Mission):
    """A mission whose world and planner may disagree about what causes failures."""

    def __init__(
        self, config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
    ) -> None:
        super().__init__(config)
        self.world.mechanism = truth
        self.estimate = self.filter.system = system
        self.believed = self.filter.mechanism = believed

    def build_context(self):  # type: ignore[no-untyped-def]
        context = super().build_context()
        context.simulator.mechanism = self.believed
        return context


def mission(config: MissionConfig, truth: Mechanism, system, believed, strategy="greedy_mc"):  # type: ignore[no-untyped-def]
    m = Believer(
        config.model_copy(update={"strategy": strategy, "auto_approve": True}),
        truth,
        system,
        believed,
    )
    m.start()
    return m.result


def run(job: tuple[str, int, str, int]) -> dict[str, object]:
    error, level, environment, seed = job
    config = MissionConfig(environment=environment, uncertainty=UNCERTAINTY, seed=seed)
    start = Mission(config)
    system, usual = start.world.system, start.estimate
    truth = true_cause(error, level, system, seed)
    data = past_incidents(config, truth)
    fit, none = Fit(usual, data), Mechanism.none(system.n)
    others = [f for f in FAMILIES if f != error]
    found, best = learn(usual, data, list(FAMILIES))
    stand_in, second = learn(usual, data, others)
    beliefs = {
        "naive": (usual, none),
        "calibrated": (calibrated(fit, none), none),
        "unforeseen": (calibrated(fit, second), second),
        "library": (calibrated(fit, best), best),
        "informed": (calibrated(fit, truth), truth),
    }
    row: dict[str, object] = {
        "error": error,
        "level": level,
        "environment": environment,
        "seed": seed,
        "library_found": found,
        "unforeseen_found": stand_in,
        "extra_share": round(extra_share(config, system, truth), 4),
        "waiting": mission(config, truth, usual, none, "noop").loss,
    }
    return row | {k: mission(config, truth, *v).loss for k, v in beliefs.items()}


def run_search(job: tuple[str, int, str, int]) -> dict[str, object]:
    """Part 1b: the same question for a systematic search."""
    error, level, environment, seed = job
    config = MissionConfig(environment=environment, uncertainty=UNCERTAINTY, seed=seed)
    start = Mission(config)
    system, usual = start.world.system, start.estimate
    truth = true_cause(error, level, system, seed)
    data = past_incidents(config, truth)
    fit, others = Fit(usual, data), [f for f in FAMILIES if f != error]
    _, second = learn(usual, data, others)
    found, best = search(usual, start.graph, data, others)
    row: dict[str, object] = {
        "error": error,
        "level": level,
        "environment": environment,
        "seed": seed,
        "found": found,
        "unforeseen": mission(config, truth, calibrated(fit, second), second).loss,
        "search": mission(config, truth, calibrated(fit, best), best).loss,
        "informed": mission(config, truth, calibrated(fit, truth), truth).loss,
    }
    return row


def extra_share(config: MissionConfig, system: CompiledSystem, truth: Mechanism) -> float:
    """Share of failures caused by the extra cause when nobody acts, from the true hazards."""
    data = past_incidents(config, truth, count=40, act=False)
    fit = Fit(system, data)
    extra = fit.unmapped(truth) + fit._strike_hazard(truth)
    events = fit.share(fit.mapped + extra)
    return float((events * extra).sum() / max((events * (fit.mapped + extra)).sum(), 1e-9))


ARMS = ("waiting", "naive", "calibrated", "unforeseen", "library", "search", "informed")


def gaps(rows: list[dict[str, object]], arm: str, reference: str = "informed") -> np.ndarray:
    return np.array([float(str(r[arm])) - float(str(r[reference])) for r in rows])


def report(rows: list[dict[str, object]]) -> str:
    """Mean loss per arm, and what is lost to ``informed``: mean, 95% interval and p-value."""
    arms = [a for a in ARMS if a in rows[0]]
    losers = [a for a in arms if a not in ("waiting", "informed")]
    lines = [f"{'':10}{'share':>6}" + "".join(f"{a:>12}" for a in arms)]
    cases = sorted({(str(r["error"]), int(str(r["level"]))) for r in rows})
    tests = []
    for error, level in cases:
        part = [r for r in rows if r["error"] == error and int(str(r["level"])) == level]
        share = np.mean([float(str(r.get("extra_share", 0))) for r in part])
        means = [np.mean([float(str(r[a])) for r in part]) for a in arms]
        lines.append(f"{error:8}{level:2}{share:6.2f}" + "".join(f"{m:12.4f}" for m in means))
        for arm in losers:
            x = gaps(part, arm)
            error_of_mean = x.std(ddof=1) / len(x) ** 0.5
            half = student.ppf(0.975, len(x) - 1) * error_of_mean
            p = 2 * student.sf(abs(x.mean()) / max(error_of_mean, 1e-12), len(x) - 1)
            tests.append((error, level, arm, x.mean(), half, p))
    lines.append("\nLoss above informed, with Holm correction over the nine cases of an arm")
    for arm in losers:
        mine = [t for t in tests if t[2] == arm]
        ranked = sorted((t for t in mine if t[1] > 0), key=lambda t: t[5])
        adjusted, worst = {}, 0.0
        for k, t in enumerate(ranked):
            worst = max(worst, min(1.0, t[5] * (len(ranked) - k)))
            adjusted[t[:2]] = worst
        for error, level, _, mean, half, _p in mine:
            p_text = f"p={adjusted[error, level]:.4f}" if level else "no extra cause"
            lines.append(f"{arm:12}{error:8}{level}  {mean:+.4f} ± {half:.4f}  {p_text}")
    return "\n".join(lines)


def main(part: str, cases: list[tuple[str, int]] | None = None) -> list[dict[str, object]]:
    first, count = SEEDS[part]
    cases = cases or [(e, k) for e in LEVELS for k in (1, 2, 3)] + [("storm", 0)]
    jobs = [(e, k, env, first + s) for e, k in cases for s in range(count) for env in ENVIRONMENTS]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        work = run_search if part.startswith("search") else run
        rows = list(pool.map(work, jobs, chunksize=2))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(report(rows))
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "development")
