"""Can a budgeted search find a more damaging pair of entry points than the baselines?

The plan and the frozen marks are in docs/attacker.md. Every method is given the same budget of
simulations, returns one pair, and the pairs are judged together on fresh random numbers so the
comparison is about the pair each method chose, not the noise left in its own measurements.

Usage: python research/attacker_study.py PART, where PART is "development" or "judgement".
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

from adie.audit import attacker as atk
from adie.audit.attack import AttackSimulator
from adie.experiments.stats import bootstrap_ci, holm, signed_rank_p
from adie.runtime.mission import MissionConfig

OUT = Path(__file__).parents[1] / "results" / "attacker"
DOMAINS = ("cybersecurity", "supply_chain", "infrastructure")
SIZES = (24, 32, 48)
STEPS = 24
BUDGET_PER = 80  # simulations per node, total; a tight budget, chosen on development seeds
CONFIRM = 6000  # fresh paired simulations that judge each chosen pair
METHODS = ("attacker", "two_best", "greedy", "random")
BASELINES = ("two_best", "greedy", "random")


def systems(part: str) -> list[tuple[str, int, int]]:
    """(domain, size, seed) for each system. Judgement uses the reserved seeds 6000-6039."""
    if part == "judgement":
        return [(DOMAINS[i % 3], SIZES[(i // 3) % 3], 6000 + i) for i in range(40)]
    return [
        (dom, size, 60000 + di * 1000 + si * 100 + k)
        for di, dom in enumerate(DOMAINS)
        for si, size in enumerate(SIZES)
        for k in range(6)
    ]


def run(job: tuple[str, int, int]) -> dict[str, object]:
    domain, size, seed = job
    graph = MissionConfig(environment=domain, size=size, seed=seed, steps=STEPS).scenario().graph
    system = graph.compile()
    budget = system.n * BUDGET_PER
    sim = AttackSimulator(system, steps=STEPS, seed=seed)
    found = {
        "attacker": atk.attacker(sim, budget=budget),
        "two_best": atk.two_best(sim, budget=budget),
        "greedy": atk.greedy(sim, budget=budget),
        "random": atk.random_pairs(sim, budget=budget, seed=seed),
    }
    pairs = [list(found[m].pair) for m in METHODS]
    damage = sim.run(pairs, n_sims=CONFIRM, channel="judge").mean_lost()
    row: dict[str, object] = {"domain": domain, "size": size, "seed": seed, "budget": budget}
    for i, m in enumerate(METHODS):
        row[m] = round(float(damage[i]), 5)
        row[f"{m}_pair"] = "+".join(system.ids[j] for j in found[m].pair)
        row[f"{m}_rollouts"] = found[m].rollouts
    return row


def report(rows: list[dict[str, object]]) -> str:
    att = np.array([float(r["attacker"]) for r in rows])  # type: ignore[arg-type]
    lines = [
        f"{len(rows)} systems   budget = n*{BUDGET_PER} rollouts   confirm = {CONFIRM} sims\n",
        f"{'method':10}{'mean damage':>13}{'mean rollouts':>15}",
    ]
    for m in METHODS:
        dmg = np.mean([float(r[m]) for r in rows])  # type: ignore[arg-type]
        spent = np.mean([float(r[f"{m}_rollouts"]) for r in rows])  # type: ignore[arg-type]
        lines.append(f"{m:10}{dmg:13.4f}{spent:15.0f}")

    lines.append("\nattacker - baseline, paired across systems (mark: 95% interval above zero)")
    diffs = {m: att - np.array([float(r[m]) for r in rows]) for m in BASELINES}  # type: ignore[arg-type]
    adjusted = dict(zip(BASELINES, holm([signed_rank_p(diffs[m]) for m in BASELINES]), strict=True))
    verdict = []
    for m in BASELINES:
        low, high = bootstrap_ci(diffs[m])
        passed = low > 0
        verdict.append(passed)
        lines.append(
            f"vs {m:10}{diffs[m].mean():+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  "
            f"Holm p={adjusted[m]:.4f}  win%={(diffs[m] > 1e-9).mean():.2f}  "
            f"{'PASS' if passed else 'tie/fail'}"
        )
    lines.append(f"\nMark met against all three baselines: {all(verdict)}")
    return "\n".join(lines)


def main(part: str) -> list[dict[str, object]]:
    jobs = systems(part)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(report(rows))
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "development")
