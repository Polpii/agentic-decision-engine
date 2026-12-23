"""Does the repair from incidents do more than stop the planner from isolating?

Reviews of the paper noted that under a missing overload (rebound 3) a planner forbidden to isolate
does as well as one that knows the cause, so a search that only learns "isolation is bad" looks like
a full repair. This study puts the search where isolating is worth something (six public grid
topologies, on which isolation was worth 0.04 to 0.08 in docs/direction.md) and where the hidden
overload follows only some isolations, so that the right repair keeps the safe ones. It compares the
search with a planner that never isolates. The plan is in docs/isolation-repair.md.

Usage:
    python research/isolation_repair.py PART           PART is a key of SEEDS
    python research/isolation_repair.py report PART    print the report of a finished part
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
from direction import UNCERTAINTY, by_system, interval, no_isolation, provenance, waiting
from generality import configuration as grid_configuration
from incidents import FAMILIES, neighbours, past_incidents, search
from scipy.stats import t as student
from wrong_simulator import LEVELS, Believer, true_cause

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "isolation-repair"
SEEDS = {
    "timing": (79_950, 1),
    "check": (79_900, 1),
    "development": (79_000, 3),
    "judgement": (89_000, 30),
}
SYSTEMS = ("ieee14", "ieee24", "ieee30", "ieee39", "ieee57", "rts73")
#: Families the search may also choose, as in the earlier studies: never the true one.
KNOWN = [f for f in FAMILIES if f != "rebound"]
#: Name, hidden cause, policy of the operators in the incidents.
VARIANTS = (
    ("overload on every neighbour", "rebound", "random"),
    ("overload on generators only", "on generators", "random"),
    ("overload after a generator is isolated", "after generators", "random"),
    ("overload on generators, reactive operators", "on generators", "reactive"),
    ("overload on every neighbour, reactive operators", "rebound", "reactive"),
    ("no hidden cause, reactive operators", "none", "reactive"),
)
#: The variants whose mark asks the search to beat never isolating.
MARKED = (
    "overload on generators only",
    "overload after a generator is isolated",
    "overload on generators, reactive operators",
)


def generators(config: MissionConfig) -> np.ndarray:
    """1 for a generator bus, 0 otherwise, in the order of the compiled system."""
    return np.array([float(n.kind == "generator") for n in config.graph.nodes], F32)  # type: ignore[union-attr]


def causes(config: MissionConfig, system: CompiledSystem, seed: int) -> dict[str, Mechanism]:
    """The hidden causes, all at the per-link hazard of rebound 3.

    "on generators" is in the search's language (isolated -> any neighbour -> a generator);
    "after generators" is not: the language cannot say which isolated node triggers the overload.
    """
    near, gen = neighbours(system), generators(config)
    strength = F32(LEVELS["rebound"][2])
    none = Mechanism.none(system.n)
    return {
        "rebound": true_cause("rebound", 3, system, seed),
        "on generators": replace(none, rebound=(strength * near * gen[None, :]).astype(F32)),
        "after generators": replace(none, rebound=(strength * near * gen[:, None]).astype(F32)),
        "none": none,
    }


class Counting(Believer):
    """A believer that counts the isolations it executes."""

    isolations = 0

    def execute(self, plan: list[Action]) -> None:
        self.isolations += sum(a.type is ActionType.ISOLATE for a in plan)
        super().execute(plan)


def plan(
    config: MissionConfig, truth: Mechanism, system: CompiledSystem, belief: Mechanism
) -> tuple[float, int]:
    m = Counting(
        config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}),
        truth,
        system,
        belief,
    )
    m.start()
    return m.result.loss, m.isolations


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = grid_configuration(system, UNCERTAINTY, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    truths = causes(config, compiled, seed)
    fixed: dict[str, dict[str, float]] = {}
    for name in {v[1] for v in VARIANTS}:
        truth = truths[name]
        naive, naive_iso = plan(config, truth, usual, none)
        reference, reference_iso = plan(config, truth, usual, truth)
        never, _ = plan(no_isolation(config), truth, usual, none)
        fixed[name] = {
            "waiting": waiting(config, truth, usual),
            "naive": naive,
            "reference": reference,
            "never": never,
            "naive_isolations": naive_iso,
            "reference_isolations": reference_iso,
        }
    rows = []
    for variant, name, policy in VARIANTS:
        data = past_incidents(config, truths[name], policy=policy)
        found, belief = search(usual, start.graph, data, KNOWN)
        loss, iso = plan(config, truths[name], usual, belief)
        rows.append(
            {"system": system, "seed": seed, "variant": variant, "found": found}
            | fixed[name]
            | {"search": loss, "search_isolations": iso}
        )
    return rows


def column(part: list[dict[str, object]], f) -> np.ndarray:  # type: ignore[no-untyped-def]
    return np.array(list(by_system(part, f).values()))  # type: ignore[arg-type]


def one_sided(values: np.ndarray) -> float:
    """p of mean < 0, t over systems."""
    n = len(values)
    se = values.std(ddof=1) / np.sqrt(n)
    return float(student.cdf(values.mean() / se, n - 1)) if se > 0 else float(values.mean() >= 0)


def report(rows: list[dict[str, object]]) -> str:
    def diff(a: str, b: str):  # type: ignore[no-untyped-def]
        return lambda r: float(r[a]) - float(r[b])

    systems = sorted({str(r["system"]) for r in rows})
    lines = [
        f"{len(systems)} systems; systems are the unit (mean ± 95% half-width over systems)",
        f"{'variant':50}{'map - ref':>17}{'never - ref':>17}{'search - ref':>17}"
        f"{'search - never':>17}{'iso ref/search':>16}  found",
    ]
    tests = {}
    for variant, *_ in VARIANTS:
        part = [r for r in rows if r["variant"] == variant]
        cells = [
            interval(column(part, diff(a, b)))
            for a, b in (
                ("naive", "reference"),
                ("never", "reference"),
                ("search", "reference"),
                ("search", "never"),
            )
        ]
        iso_ref = np.mean([float(r["reference_isolations"]) for r in part])  # type: ignore[arg-type]
        iso_search = np.mean([float(r["search_isolations"]) for r in part])  # type: ignore[arg-type]
        found: dict[str, int] = {}
        for r in part:
            found[str(r["found"])] = found.get(str(r["found"]), 0) + 1
        top = ", ".join(f"{k} {v}" for k, v in sorted(found.items(), key=lambda x: -x[1])[:2])
        lines.append(
            f"{variant:50}"
            + "".join(f"{m:+9.4f} ±{h:6.4f}" for m, h, _ in cells)
            + f"{iso_ref:8.2f}/{iso_search:5.2f}  {top}"
        )
        if variant in MARKED:
            tests[variant] = (
                column(part, diff("never", "reference")),
                column(part, diff("search", "never")),
            )
    lines.append("")
    lines.append("Marks: the search beats never isolating where the reference does (Holm over 3)")
    ps = {v: one_sided(s) for v, (_, s) in tests.items()}
    order = sorted(ps, key=ps.get)  # type: ignore[arg-type]
    holm = {
        v: min(1.0, max(ps[u] * (len(order) - k) for k, u in enumerate(order[: i + 1])))
        for i, v in enumerate(order)
    }
    met = 0
    for v, (room, gain) in tests.items():
        testable = room.mean() > 0 and one_sided(-room) < 0.05
        ok = testable and holm[v] < 0.05
        met += ok
        lines.append(
            f"  {v}: room (never - ref) {room.mean():+.4f}, "
            f"testable {'yes' if testable else 'no'}; "
            f"search - never {gain.mean():+.4f}, Holm p={holm[v]:.4f}  {'MET' if ok else 'NOT MET'}"
        )
    lines.append(f"  {met} of {len(tests)} marks met")
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (v if k in ("system", "variant", "found") else float(v)) for k, v in r.items()}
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
