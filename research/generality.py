"""Does the wrong-simulator result hold for other planners, noise levels and public grid shapes?

The plan, the conditions and the marks are in docs/generality.md.

Usage: python research/generality.py PART, where PART is "check", "development" or "judgement".
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from incidents import FAMILIES, Fit, calibrated, past_incidents, search
from scipy.stats import t as student
from wrong_simulator import mission, true_cause

from adie.core.mechanism import Mechanism
from adie.core.model import Edge, Node, SystemGraph
from adie.core.rng import stream
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import Mission, MissionConfig

GRIDS = Path(__file__).parent / "grids"
OUT = Path(__file__).parents[1] / "results" / "generality"
SEEDS = {"check": (74_900, 1), "development": (74_000, 2), "judgement": (84_000, 40)}
PLANNERS = ("greedy_mc", "cem", "milp")
UNCERTAINTIES = (0.2, 0.4, 0.6)
CASES = (("rebound", 2), ("rebound", 3), ("storm", 3), ("remote", 3))
SYSTEMS = (*ENVIRONMENTS, "ieee39", "ieee57")


def grid(name: str) -> SystemGraph:
    """A public grid topology as a system, by the rule fixed in the plan."""
    data = json.loads((GRIDS / f"{name}.json").read_text(encoding="utf-8"))
    rng = stream(zlib.crc32(name.encode()), "map")
    peak = max(b["demand_mw"] for b in data["buses"]) or 1.0
    nodes = []
    for b in data["buses"]:
        if b["type"] != "load":
            kind, criticality = "generator", 0.9
        elif b["demand_mw"] > 0:
            kind, criticality = "load", 0.3 + 0.6 * b["demand_mw"] / peak
        else:
            kind, criticality = "transfer", 0.3
        nodes.append(
            Node(
                id=f"bus-{b['bus']}",
                name=f"Bus {b['bus']}",
                kind=kind,
                criticality=round(criticality, 4),
                hazard=round(float(rng.uniform(0.002, 0.008)), 5),
                vulnerability=round(float(rng.uniform(0.8, 1.2)), 4),
                recovery=round(float(rng.uniform(0.05, 0.15)), 4),
                cost_factor=round(float(rng.uniform(0.8, 1.2)), 4),
            )
        )
    edges = [
        Edge(
            source=f"bus-{a}",
            target=f"bus-{b}",
            propagation=round(float(rng.uniform(0.1, 0.3)), 4),
            dependency=round(float(rng.uniform(0.3, 0.7)), 4),
        )
        for x, y in data["lines"]
        for a, b in ((x, y), (y, x))
    ]
    return SystemGraph(
        name=data["name"],
        domain="custom",
        nodes=nodes,
        edges=edges,
        metadata={"source": data["source"]},
    )


def configuration(system: str, uncertainty: float, seed: int) -> MissionConfig:
    if system in ENVIRONMENTS:
        return MissionConfig(environment=system, uncertainty=uncertainty, seed=seed)
    graph = grid(system)
    rng = stream(seed, "start", system)
    count = max(2, round(len(graph.nodes) / 15))
    start = [graph.nodes[int(k)].id for k in rng.choice(len(graph.nodes), count, replace=False)]
    return MissionConfig(graph=graph, initial_failures=start, uncertainty=uncertainty, seed=seed)


def run(job: tuple[str, int, float, str, int]) -> list[dict[str, object]]:
    """One world: the search learns once, then every planner plans with each belief."""
    error, level, uncertainty, system, seed = job
    config = configuration(system, uncertainty, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    truth = true_cause(error, level, compiled, seed)
    data = past_incidents(config, truth)
    fit, none = Fit(usual, data), Mechanism.none(compiled.n)
    others = [f for f in FAMILIES if f != error]
    found, best = search(usual, start.graph, data, others)
    waiting = mission(config, truth, usual, none, "noop").loss
    beliefs = {
        "naive": (usual, none),
        "search": (calibrated(fit, best), best),
        "informed": (calibrated(fit, truth), truth),
    }
    base = {"error": error, "level": level, "uncertainty": uncertainty, "system": system}
    return [
        base
        | {"seed": seed, "planner": planner, "found": found, "waiting": waiting}
        | {arm: mission(config, truth, *belief, planner).loss for arm, belief in beliefs.items()}
        for planner in PLANNERS
    ]


def interval(x: np.ndarray) -> tuple[float, float, float]:
    """Mean, half-width of the 95% t interval, and two-sided p against zero."""
    error_of_mean = x.std(ddof=1) / len(x) ** 0.5
    half = float(student.ppf(0.975, len(x) - 1) * error_of_mean)
    p = float(2 * student.sf(abs(x.mean()) / max(error_of_mean, 1e-12), len(x) - 1))
    return float(x.mean()), half, p


def holm(p: list[float]) -> list[float]:
    order, adjusted, worst = np.argsort(p), [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        worst = max(worst, min(1.0, p[i] * (len(p) - k)))
        adjusted[i] = worst
    return adjusted


def cell(rows: list[dict[str, object]], error: str, level: int, planner: str, u: float) -> list:
    return [
        r
        for r in rows
        if r["error"] == error
        and int(str(r["level"])) == level
        and r["planner"] == planner
        and float(str(r["uncertainty"])) == u
    ]


def diff(rows: list[dict[str, object]], a: str, b: str) -> np.ndarray:
    return np.array([float(str(r[a])) - float(str(r[b])) for r in rows])


def report(rows: list[dict[str, object]]) -> str:
    cells = [(p, u) for p in PLANNERS for u in UNCERTAINTIES]
    lines = ["Mean loss per cell and case"]
    lines.append(
        f"{'case':11}{'planner':11}{'u':>5}"
        + "".join(f"{a:>10}" for a in ("waiting", "naive", "search", "informed"))
    )
    for error, level in CASES:
        for p, u in cells:
            part = cell(rows, error, level, p, u)
            if part:
                means = [
                    np.mean([float(str(r[a])) for r in part])
                    for a in ("waiting", "naive", "search", "informed")
                ]
                lines.append(
                    f"{error}{level:<4}{p:11}{u:5.1f}" + "".join(f"{m:10.4f}" for m in means)
                )

    lines.append("\nMark 1: naive minus waiting, rebound 3 (Holm over nine cells)")
    tests = [interval(diff(cell(rows, "rebound", 3, p, u), "naive", "waiting")) for p, u in cells]
    adjusted = holm([t[2] for t in tests])
    met = 0
    for (p, u), (mean, half, _), q in zip(cells, tests, adjusted, strict=True):
        ok = mean > 0 and q < 0.05
        met += ok
        lines.append(
            f"  {p:10}{u:4.1f}  {mean:+.4f} ± {half:.4f}  Holm p={q:.4f}  {'yes' if ok else 'no'}"
        )
    grids_ok = True
    for system in ("ieee39", "ieee57"):
        mine = [
            r
            for r in rows
            if r["system"] == system and r["error"] == "rebound" and int(str(r["level"])) == 3
        ]
        seeds = sorted({int(str(r["seed"])) for r in mine})
        per_seed = np.array(
            [
                np.mean(diff([r for r in mine if int(str(r["seed"])) == s], "naive", "waiting"))
                for s in seeds
            ]
        )
        if len(per_seed) > 1:
            mean, half, _ = interval(per_seed)
            grids_ok &= mean - half > 0
            lines.append(
                f"  {system} alone, nine cells averaged per seed: {mean:+.4f} ± {half:.4f}"
            )
    lines.append(
        f"  met in {met} of 9 cells; grids above zero: {grids_ok}; "
        f"MARK 1 {'MET' if met >= 7 and grids_ok else 'NOT MET'}"
    )

    lines.append("\nMark 2: search minus informed, rebound 3 (upper 95% end below 0.010)")
    met = 0
    for p, u in cells:
        mean, half, _ = interval(diff(cell(rows, "rebound", 3, p, u), "search", "informed"))
        ok = mean + half < 0.010
        met += ok
        lines.append(f"  {p:10}{u:4.1f}  {mean:+.4f} ± {half:.4f}  {'yes' if ok else 'no'}")
    lines.append(f"  met in {met} of 9 cells; MARK 2 {'MET' if met >= 7 else 'NOT MET'}")

    lines.append("\nMark 3: naive minus informed, rebound 3 against storm 3 and remote 3")
    met = 0
    for p, u in cells:
        cost = {
            e: float(np.mean(diff(cell(rows, e, 3, p, u), "naive", "informed")))
            for e in ("rebound", "storm", "remote")
        }
        ok = cost["rebound"] > max(cost["storm"], cost["remote"])
        met += ok
        lines.append(
            f"  {p:10}{u:4.1f}  "
            + "  ".join(f"{e} {c:+.4f}" for e, c in cost.items())
            + f"  {'yes' if ok else 'no'}"
        )
    lines.append(f"  met in {met} of 9 cells; MARK 3 {'MET' if met >= 7 else 'NOT MET'}")
    return "\n".join(lines)


def main(part: str) -> None:
    first, count = SEEDS[part]
    jobs = [
        (e, k, u, s, first + i)
        for e, k in CASES
        for u in UNCERTAINTIES
        for s in SYSTEMS
        for i in range(count)
    ]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        rows = [row for batch in pool.map(run, jobs, chunksize=1) for row in batch]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(report(rows))


def reread(part: str) -> None:
    """Print the report of a finished part from its file, without running it again."""
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        rows: list[dict[str, object]] = []
        for row in csv.DictReader(f):
            typed: dict[str, object] = dict(row)
            for key in ("level", "seed"):
                typed[key] = int(row[key])
            for key in ("uncertainty", "waiting", "naive", "search", "informed"):
                typed[key] = float(row[key])
            rows.append(typed)
    print(report(rows))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        reread(sys.argv[2] if len(sys.argv) > 2 else "judgement")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "check")
