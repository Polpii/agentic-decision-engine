"""Planning on power grids whose flows cause failures: the third power-flow study.

The second study (research/power_grids.py) let the physics change what buses serve but never which
buses fail, so the topological planner took the same actions in every condition. Here every line
that the cascade trips adds hazard to the buses at its ends (research/power.py, ``feedback``). The
physics then changes what fails, what the planner observes, and what it does.

Isolating a bus removes its lines; the flow moves to the others, which may trip and damage their
buses. That is the shape of the hidden cause that made planning worse than doing nothing in the
earlier studies, overloads around an isolated node, here produced by the physics instead of written
in.

Conditions, on the same worlds: the topological world, the cascade without feedback (the second
study), and the cascade with feedback of 0.05 and 0.2 per tripped line, chosen on development seeds
so that doing nothing loses more without collapse. Arms: doing nothing; the topological planner,
with the twin's account and the self-check of research/self_check.py; the same planner gated by its
self-check; never isolating; and the planner that knows the physics. The gate's threshold is that of
the synthetic study, not tuned here. Outcomes: the mission loss and the share of demand not served.

Ratings of IEEE 14 and 57 are derived (research/power.py), so the report repeats the main
comparisons without these two grids. The study was not registered in advance. Its analyses are
those of :func:`report`, written before the evaluation seeds were run.

Usage:
    python research/feedback_grids.py PART           PART is a key of SEEDS
    python research/feedback_grids.py report PART    print the report of a finished part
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
from direction import by_system, holm, interval, no_isolation, provenance
from power import Power, grid
from power_grids import SYSTEMS, Metered, configuration
from scipy.stats import spearmanr
from self_check import Gated, WatchedDecomposed, auc
from wrong_simulator import Believer

from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.runtime.mission import Mission

OUT = Path(__file__).parents[1] / "results" / "feedback-grids"
SEEDS = {"check": (93_500, 1), "development": (93_510, 3), "evaluation": (96_200, 30)}
#: Name and hazard per tripped line; None is the topological world.
CONDITIONS = (
    ("topological", None),
    ("cascade", 0.0),
    ("feedback", 0.05),
    ("strong feedback", 0.2),
)
DERIVED = ("ieee14", "ieee57")  # grids whose ratings are derived, not from the case


class MeteredBeliever(Metered, Believer):
    pass


class MeteredWatched(Metered, WatchedDecomposed):
    pass


class MeteredGated(Metered, Gated):
    pass


def truth_of(feedback: float | None, key: str, system: CompiledSystem):  # type: ignore[no-untyped-def]
    if feedback is None:
        return Mechanism.none(system.n)
    return Power.of(key, system, feedback=feedback)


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
    for name in ("account", "record"):
        out |= getattr(m, name, {})
    return out


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    demand = grid(system, tuple(compiled.ids)).demand
    rows = []
    for name, feedback in CONDITIONS:

        def truth(feedback=feedback):  # type: ignore[no-untyped-def]
            return truth_of(feedback, system, compiled)  # a fresh copy for every mission

        row: dict[str, object] = {"system": system, "seed": seed, "condition": name}
        arms = {
            "waiting": play(MeteredBeliever, config, "noop", truth(), usual, none, demand),
            "naive": play(MeteredWatched, config, "greedy_mc", truth(), usual, none, demand),
            "gated": play(MeteredGated, config, "greedy_mc", truth(), usual, none, demand),
            "never": play(
                MeteredBeliever, no_isolation(config), "greedy_mc", truth(), usual, none, demand
            ),
            "informed": play(MeteredBeliever, config, "greedy_mc", truth(), usual, truth(), demand),
        }
        for arm, out in arms.items():
            row |= {arm: out.pop("loss"), arm + "_unserved": out.pop("unserved")}
            if arm == "naive":
                row |= out
            if arm == "gated":
                row["gated_at"] = out["gated_at"]
        rows.append(row)
    return rows


# --- analysis --------------------------------------------------------------------------------


def v(r: dict[str, object], key: str) -> float:
    return float(r[key])  # type: ignore[arg-type]


COMPARISONS = (
    ("naive - nothing", "naive", "waiting"),
    ("informed - nothing", "informed", "waiting"),
    ("informed - naive", "informed", "naive"),
    ("never - naive", "never", "naive"),
    ("gated - naive", "gated", "naive"),
)


def table(
    rows: list[dict[str, object]], suffix: str
) -> list[tuple[str, float, str, float, float, float]]:
    cells = []
    for name, _ in CONDITIONS:
        part = [r for r in rows if r["condition"] == name]
        level = float(np.mean([v(r, "waiting" + suffix) for r in part]))
        for label, a, b in COMPARISONS:
            diff = by_system(part, lambda r, a=a, b=b: v(r, a + suffix) - v(r, b + suffix))
            m, h, p = interval(np.array(list(diff.values())))
            cells.append((name, level, label, m, h, p))
    return cells


def report(rows: list[dict[str, object]]) -> str:
    systems = sorted({str(r["system"]) for r in rows})
    lines = [
        f"{len(systems)} grids, {len(rows) // len(CONDITIONS)} worlds per condition; grids are "
        "the unit: mean ± 95% half-width, two-sided p, Holm over the table of each outcome",
    ]
    for outcome, suffix in (("mission loss", ""), ("demand not served", "_unserved")):
        lines += ["", outcome]
        cells = table(rows, suffix)
        for (name, level, label, m, h, p), q in zip(
            cells, holm([c[-1] for c in cells]), strict=True
        ):
            lines.append(
                f"  {name:16} nothing {level:.3f}  {label:19}{m:+8.4f} ±{h:7.4f}"
                f"  p={p:.3f} Holm {q:.3f}"
            )
    lines += ["", "Exact account of the topological planner (mission loss; grids as unit)"]
    measures = {
        "harm": lambda r: v(r, "naive") - v(r, "waiting"),
        "twin harm": lambda r: -v(r, "gain_world"),
        "believed gain": lambda r: v(r, "gain_planner"),
        "optimism": lambda r: v(r, "gain_planner") - v(r, "gain_world"),
        "  of it, physics": lambda r: v(r, "gain_planner") - v(r, "gain_cause"),
        "self-check": lambda r: v(r, "self_check"),
        "isolations": lambda r: v(r, "isolations"),
    }
    for name, _ in CONDITIONS:
        part = [r for r in rows if r["condition"] == name]
        for label, g in measures.items():
            m, h, p = interval(np.array(list(by_system(part, g).values())))
            lines.append(f"  {name:16} {label:18}{m:+8.4f} ±{h:7.4f}  p={p:.3f}")
        gate = float(np.mean([v(r, "gated_at") >= 0 for r in part]))
        lines.append(f"  {name:16} gate closed in {gate:.0%} of worlds")
    lines += ["", "Does the physics change the planner's actions? Worlds whose isolations differ"]
    base = {
        (r["system"], r["seed"]): v(r, "isolations") for r in rows if r["condition"] == "cascade"
    }
    for name, _ in CONDITIONS[2:]:
        part = [r for r in rows if r["condition"] == name]
        differ = np.mean([v(r, "isolations") != base[(r["system"], r["seed"])] for r in part])
        lines.append(f"  {name:16} against the cascade without feedback: {differ:.0%}")
    lines += ["", "Self-check against the twin (worlds pooled, by condition)"]
    for name, _ in CONDITIONS:
        part = [r for r in rows if r["condition"] == name]
        omega = np.array([v(r, "gain_planner") - v(r, "gain_world") for r in part])
        x = np.array([v(r, "self_check") for r in part])
        harmful = np.array([v(r, "gain_world") < 0 for r in part])
        lines.append(
            f"  {name:16} Spearman {spearmanr(x, omega).statistic:+.2f}  AUC for a true loss "
            f"{auc(x, harmful):.2f} ({int(harmful.sum())} worlds with one)"
        )
    lines += ["", f"Without the grids with derived ratings ({', '.join(DERIVED)}), mission loss"]
    kept = [r for r in rows if r["system"] not in DERIVED]
    for name, level, label, m, h, p in table(kept, ""):
        lines.append(f"  {name:16} nothing {level:.3f}  {label:19}{m:+8.4f} ±{h:7.4f}  p={p:.3f}")
    lines += ["", "Per grid, naive - nothing and gated - naive (mission loss)"]
    for name, _ in CONDITIONS:
        part = [r for r in rows if r["condition"] == name]
        cells = []
        for s in systems:
            here = [r for r in part if r["system"] == s]
            a = float(np.mean([v(r, "naive") - v(r, "waiting") for r in here]))
            b = float(np.mean([v(r, "gated") - v(r, "naive") for r in here]))
            cells.append(f"{s}: {a:+.3f} / {b:+.3f}")
        lines.append(f"  {name:16} " + "  ".join(cells))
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
    workers = int(os.environ.get("ADIE_WORKERS", max(1, (os.cpu_count() or 2) * 5 // 8)))
    with ProcessPoolExecutor(workers) as pool:  # fewer workers where memory is short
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
