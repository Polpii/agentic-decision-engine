"""Planning with a topological simulator on grids whose overloads follow a DC power flow.

Reviews of the paper asked whether its findings survive a world with physics: on a real grid, the
overload that follows the loss or isolation of a bus is set by how flows redistribute, not by a
hazard on the neighbours. Here the world adds the overloads of research/physics.py to the usual
dynamics of the six public grids, while every planner keeps the topological simulator of the
earlier studies, which knows nothing of flows. This study was not registered in advance; its
seeds are new and its settings were chosen on development seeds only (see docs/physical-grids.md).

For every world it compares doing nothing, planning with the usual simulator (audited at every
decision against a simulator that has the physics), planning with a simulator that has a phantom
overload after every isolation (an error that discourages isolating), never isolating, and
planning with the cause that the search of research/incidents.py finds in twenty past incidents.

Usage:
    python research/physical_grids.py PART           PART is a key of SEEDS
    python research/physical_grids.py report PART    print the report of a finished part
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
from direction import UNCERTAINTY, Audited, by_system, interval, no_isolation, provenance
from generality import configuration as grid_configuration
from incidents import FAMILIES, past_incidents, search
from physics import Physics
from scipy.stats import spearmanr
from wrong_simulator import Believer, true_cause

from adie.core.interventions import ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "physical-grids"
SEEDS = {
    "pilot": (92_000, 1),  # strengths 0.5 and 2.0 with margin 0.5: the grids collapsed
    "development": (92_100, 3),
    "evaluation": (94_000, 30),
}
SYSTEMS = ("ieee14", "ieee24", "ieee30", "ieee39", "ieee57", "rts73")
#: Hazard per unit of overload, and the margin of line ratings over the intact grid's flows.
#: Strength 0 is the control: the same worlds without overloads.
STRENGTHS = (0.0, 0.1, 0.4)
MARGIN = 1.0
KNOWN = list(FAMILIES)  # the search may choose any family: none of them is the truth here


class Tracked(Audited):
    """An audited mission that also counts isolations of nodes the world has as working."""

    working_isolations = 0

    def execute(self, plan):  # type: ignore[no-untyped-def]
        failed = self.world.state.failed
        self.working_isolations += sum(
            a.type is ActionType.ISOLATE and failed[self.world.system.index[a.target]] == 0
            for a in plan
        )
        super().execute(plan)


def mission(
    config: MissionConfig,
    truth: Physics,
    system: CompiledSystem,
    belief: Mechanism,
    strategy: str = "greedy_mc",
) -> dict[str, float]:
    """Loss, share of demand not served, isolations and the audit of one mission."""
    truth.shed.clear()
    cls = Tracked if strategy == "greedy_mc" else Believer
    m = cls(
        config.model_copy(update={"strategy": strategy, "auto_approve": True}),
        truth,
        system,
        belief,
    )  # type: ignore[arg-type]
    m.start()
    out = {"loss": m.result.loss, "shed": float(np.mean(truth.shed))}
    if isinstance(m, Tracked):
        out |= m.audit | {"working_isolations": float(m.working_isolations)}
        out["optimism"] = out["believed_gain"] - out["true_gain"]
    return out


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = grid_configuration(system, UNCERTAINTY, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    phantom = true_cause("rebound", 3, compiled, seed)
    rows = []
    for strength in STRENGTHS:
        truth = Physics.load(system, compiled, strength, MARGIN)
        data = {p: past_incidents(config, truth, policy=p) for p in ("random", "reactive")}
        found = {p: search(usual, start.graph, d, KNOWN) for p, d in data.items()}
        arms = {
            "waiting": mission(config, truth, usual, none, "noop"),
            "naive": mission(config, truth, usual, none),
            "phantom": mission(config, truth, usual, phantom),
            "never": mission(no_isolation(config), truth, usual, none),
            "search": mission(config, truth, usual, found["random"][1]),
            "search_reactive": mission(config, truth, usual, found["reactive"][1]),
        }
        row: dict[str, object] = {
            "system": system,
            "seed": seed,
            "strength": strength,
            "found": found["random"][0],
            "found_reactive": found["reactive"][0],
        }
        for arm, out in arms.items():
            for k, v in out.items():
                row[f"{arm}_{k}" if k != "loss" else arm] = v
        rows.append(row)
    return rows


def report(rows: list[dict[str, object]]) -> str:
    def diff(a: str, b: str):  # type: ignore[no-untyped-def]
        return lambda r: float(r[a]) - float(r[b])

    lines = []
    for strength in sorted({float(r["strength"]) for r in rows}):  # type: ignore[arg-type]
        part = [r for r in rows if float(r["strength"]) == strength]  # type: ignore[arg-type]
        systems = sorted({str(r["system"]) for r in part})
        lines.append(f"strength {strength}: {len(systems)} systems, {len(part)} worlds")
        lines.append(
            "  waiting loss {:.3f}, demand not served {:.3f} (waiting) {:.3f} (naive)".format(
                np.mean([float(r["waiting"]) for r in part]),  # type: ignore[arg-type]
                np.mean([float(r["waiting_shed"]) for r in part]),  # type: ignore[arg-type]
                np.mean([float(r["naive_shed"]) for r in part]),  # type: ignore[arg-type]
            )
        )
        for a, b in (
            ("naive", "waiting"),
            ("phantom", "waiting"),
            ("never", "waiting"),
            ("naive", "never"),
            ("phantom", "naive"),
            ("search", "never"),
            ("search", "naive"),
            ("search_reactive", "never"),
            ("search_reactive", "naive"),
        ):
            values = np.array(list(by_system(part, diff(a, b)).values()))
            m, h, p = interval(values)
            worse = int((values > 0).sum())
            lines.append(
                f"  {a:>16} - {b:<8}{m:+.4f} ± {h:.4f}  p={p:.3f}  higher on {worse}/{len(values)}"
            )
        for arm in ("naive", "phantom", "search", "search_reactive"):
            iso = np.mean([float(r[f"{arm}_isolations"]) for r in part])  # type: ignore[arg-type]
            work = np.mean([float(r[f"{arm}_working_isolations"]) for r in part])  # type: ignore[arg-type]
            opt = np.mean([float(r[f"{arm}_optimism"]) for r in part])  # type: ignore[arg-type]
            lines.append(
                f"  {arm:>16}: isolations {iso:.2f} (of working nodes {work:.2f}), "
                f"optimism {opt:+.4f}"
            )
        for arm in ("naive", "phantom"):
            harm = [float(r[arm]) - float(r["waiting"]) for r in part]  # type: ignore[arg-type]
            opt = [float(r[f"{arm}_optimism"]) for r in part]  # type: ignore[arg-type]
            rho = spearmanr(opt, harm).statistic
            lines.append(f"  {arm}: Spearman(optimism, harm) over worlds {rho:.2f}")
        for key in ("found", "found_reactive"):
            counts: dict[str, int] = {}
            for r in part:
                counts[str(r[key])] = counts.get(str(r[key]), 0) + 1
            top = sorted(counts.items(), key=lambda x: -x[1])[:3]
            lines.append(f"  {key}: " + ", ".join(f"{k} {v}" for k, v in top))
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    text = ("system", "found", "found_reactive")
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (v if k in text else float(v)) for k, v in r.items()} for r in csv.DictReader(f)
        ]


def main(part: str) -> None:
    first, count = SEEDS[part]
    jobs = [(s, first + i) for i in range(count) for s in reversed(SYSTEMS)]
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
