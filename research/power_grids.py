"""Planning with a topological simulator on grids whose service follows a DC power flow.

The second power-flow study of the paper, after reviews of the first (research/physical_grids.py,
docs/physical-grids.md). The world is research/power.py: buses out of the network take their
demand with them, islands shed what they cannot produce, and overloaded lines trip in a cascade.
The planners of the earlier studies keep their topological simulator, in which an isolated bus
keeps part of its service and flows do not exist. A planner that knows the physics is the
reference.

The reviews also found the first study's grids in near-total collapse even without physics, so this
study starts from fewer failures and a slower spread, chosen on development seeds so that doing
nothing loses a moderate share of demand (docs/power-grids.md).

Conditions: the topological world (no physics), islands without trips, and the full cascade, the
last also with demand and output raised by 10%. Arms: doing nothing, the topological planner
(with the exact account of research/decomposition.py), the same planner forbidden to isolate, and
the planner that knows the physics. Outcomes: the mission loss and the share of demand not served,
sum over buses of demand times (1 - service), over the mission.

The study was not registered in advance. Its analyses are those of :func:`report`, written before
the evaluation seeds were run.

Usage:
    python research/power_grids.py PART           PART is a key of SEEDS
    python research/power_grids.py report PART    print the report of a finished part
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
from decomposition import Decomposed
from direction import UNCERTAINTY, by_system, holm, interval, no_isolation, provenance
from generality import grid as topology
from power import Power, grid
from wrong_simulator import Believer

from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.core.rng import stream
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "power-grids"
SEEDS = {"check": (92_500, 1), "development": (92_510, 3), "evaluation": (95_200, 30)}
SYSTEMS = ("ieee14", "ieee24", "ieee30", "ieee39", "ieee57", "rts73")
START = 2  # buses failed at the start
SPREAD = 0.25  # factor on the propagation of every line, against the earlier studies
#: Factor on the dependency of service along every line. In a grid, power flow is what couples
#: service, so the topological coupling is removed; the physics restores a coupling in the world.
DEPENDENCY = 0.0
#: Name, whether lines trip, demand and output against the case.
CONDITIONS = (
    ("topological", None, 1.0),
    ("islands", False, 1.0),
    ("cascade", True, 1.0),
    ("stressed cascade", True, 1.1),
)


def configuration(system: str, seed: int) -> MissionConfig:
    graph = topology(system)
    edges = [
        e.model_copy(
            update={"propagation": e.propagation * SPREAD, "dependency": e.dependency * DEPENDENCY}
        )
        for e in graph.edges
    ]
    graph = graph.model_copy(update={"edges": edges})
    rng = stream(seed, "start", system)
    start = [graph.nodes[int(k)].id for k in rng.choice(len(graph.nodes), START, replace=False)]
    return MissionConfig(graph=graph, initial_failures=start, uncertainty=UNCERTAINTY, seed=seed)


class Metered:
    """Records the share of demand not served after every step of the world."""

    demand: np.ndarray
    unserved: list[float]

    def _sense(self, first: bool = False) -> None:
        super()._sense(first)  # type: ignore[misc]
        if not first:
            service = self.world.state.service  # type: ignore[attr-defined]
            self.unserved.append(float(self.demand @ (1 - service) / self.demand.sum()))


class MeteredBeliever(Metered, Believer):
    pass


class MeteredDecomposed(Metered, Decomposed):
    pass


def play(cls, config, strategy, truth, system, believed, demand):  # type: ignore[no-untyped-def]
    m = cls(
        config.model_copy(update={"strategy": strategy, "auto_approve": True}),
        truth,
        system,
        believed,
    )
    m.demand, m.unserved = demand, []
    m.start()
    out = {"loss": m.result.loss, "unserved": float(np.mean(m.unserved))}
    if isinstance(m, Decomposed):
        out |= m.account
    return out


def truth_of(name: str, key: str, system: CompiledSystem):  # type: ignore[no-untyped-def]
    _, trips, load = next(c for c in CONDITIONS if c[0] == name)
    if trips is None:
        return Mechanism.none(system.n)
    return Power.of(key, system, trips=trips, load=load)


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    demand = grid(system, tuple(compiled.ids)).demand
    rows = []
    for name, *_ in CONDITIONS:
        truth = truth_of(name, system, compiled)
        knows = truth_of(name, system, compiled)  # its own copy, so the world's record stays clean
        row: dict[str, object] = {"system": system, "seed": seed, "condition": name}
        wait = play(MeteredBeliever, config, "noop", truth, usual, none, demand)
        naive = play(MeteredDecomposed, config, "greedy_mc", truth, usual, none, demand)
        never = play(MeteredBeliever, no_isolation(config), "greedy_mc", truth, usual, none, demand)
        informed = play(MeteredBeliever, config, "greedy_mc", truth, usual, knows, demand)
        row |= {"waiting": wait["loss"], "waiting_unserved": wait["unserved"]}
        row |= {"naive": naive["loss"], "naive_unserved": naive["unserved"]}
        row |= {k: v for k, v in naive.items() if k not in ("loss", "unserved")}
        row |= {"never": never["loss"], "never_unserved": never["unserved"]}
        row |= {"informed": informed["loss"], "informed_unserved": informed["unserved"]}
        rows.append(row)
    return rows


# --- analysis --------------------------------------------------------------------------------


def report(rows: list[dict[str, object]]) -> str:
    def f(a: str, b: str):  # type: ignore[no-untyped-def]
        return lambda r: float(r[a]) - float(r[b])  # type: ignore[arg-type]

    systems = sorted({str(r["system"]) for r in rows})
    comparisons = [
        ("naive - nothing", "naive", "waiting"),
        ("never - nothing", "never", "waiting"),
        ("informed - nothing", "informed", "waiting"),
        ("naive - informed", "naive", "informed"),
        ("naive - never", "naive", "never"),
    ]
    lines = [
        f"{len(systems)} grids, {len(rows) // len(CONDITIONS)} worlds per condition; grids are "
        "the unit: mean ± 95% half-width, two-sided p, Holm over the table of each outcome",
    ]
    for outcome, suffix in (("mission loss", ""), ("demand not served", "_unserved")):
        lines += ["", outcome]
        cells, ps = [], []
        for name, *_ in CONDITIONS:
            part = [r for r in rows if r["condition"] == name]
            level = np.mean([float(r["waiting" + suffix]) for r in part])  # type: ignore[arg-type]
            for label, a, b in comparisons:
                m, h, p = interval(
                    np.array(list(by_system(part, f(a + suffix, b + suffix)).values()))
                )
                cells.append((name, level, label, m, h, p))
                ps.append(p)
        for (name, level, label, m, h, p), q in zip(cells, holm(ps), strict=True):
            lines.append(
                f"  {name:17} nothing {level:.3f}  {label:20}{m:+8.4f} ±{h:7.4f}"
                f"  p={p:.3f} Holm {q:.3f}"
            )
    lines += ["", "Exact account of the topological planner (mission loss; grids as unit)"]
    for name, *_ in CONDITIONS:
        part = [r for r in rows if r["condition"] == name]
        for label, g in (
            ("harm", f("naive", "waiting")),
            ("twin harm", lambda r: -float(r["gain_world"])),  # type: ignore[arg-type]
            ("believed gain", lambda r: float(r["gain_planner"])),  # type: ignore[arg-type]
            ("optimism", lambda r: float(r["gain_planner"]) - float(r["gain_world"])),  # type: ignore[arg-type]
            ("  of it, physics", lambda r: float(r["gain_planner"]) - float(r["gain_cause"])),  # type: ignore[arg-type]
        ):
            m, h, p = interval(np.array(list(by_system(part, g).values())))
            lines.append(f"  {name:17} {label:18}{m:+8.4f} ±{h:7.4f}  p={p:.3f}")
    lines += ["", "Per grid, naive - nothing (mean ± 95% half-width over worlds)"]
    for name, *_ in CONDITIONS:
        part = [r for r in rows if r["condition"] == name]
        cells = []
        for s in systems:
            for suffix in ("", "_unserved"):
                x = np.array(
                    [f("naive" + suffix, "waiting" + suffix)(r) for r in part if r["system"] == s]
                )
                m, h, _ = interval(x)
                cells.append(f"{m:+.3f}±{h:.3f}")
        lines.append(
            f"  {name:17} "
            + "  ".join(f"{s}: {cells[2 * k]} / {cells[2 * k + 1]}" for k, s in enumerate(systems))
        )
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (v if k in ("system", "condition") else float(v)) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def main(part: str) -> None:
    first, count = SEEDS[part]
    jobs = [(s, first + i) for i in range(count) for s in SYSTEMS]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        rows = [r for batch in pool.map(run, jobs, chunksize=1) for r in batch]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance(part, first, count, OUT)
    print(report(read(part)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        print(report(read(sys.argv[2])))
    else:
        main(sys.argv[1])
