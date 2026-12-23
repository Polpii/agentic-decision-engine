"""When does the search over simple causes stop repairing the simulator?

The hidden cause is the overload of the neighbours of an isolated node at full strength (rebound 3),
the case where trusting the map does worst. The search is run with the best case of the earlier
studies and with harder ones: the exact cause removed from its language, a cause outside the
language, incidents in which operators target their isolations, incidents without any action, fewer
incidents, and worlds with no hidden cause at all. The plan is in docs/search-robustness.md.

Usage:
    python research/search_robustness.py PART           PART is a key of SEEDS
    python research/search_robustness.py report PART    print the report of a finished part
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
from direction import SYSTEMS, by_system, configuration, interval, provenance, waiting
from incidents import FAMILIES, neighbours, past_incidents, search
from wrong_simulator import LEVELS, Believer, true_cause

from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "search-robustness"
SEEDS = {"check": (77_900, 1), "development": (77_000, 2), "judgement": (87_000, 20)}
#: Families the search may also choose, as in the earlier studies: never the true one.
KNOWN = [f for f in FAMILIES if f != "rebound"]
#: Name, true cause, incidents, policy of the operators, and sentences removed from the language.
VARIANTS = (
    ("best case", "rebound", 20, "random", False),
    ("exact cause removed", "rebound", 20, "random", True),
    ("cause outside the language", "two hops", 20, "random", False),
    ("targeted isolations", "rebound", 20, "targeted", False),
    ("no actions in incidents", "rebound", 20, "none", False),
    ("ten incidents", "rebound", 10, "random", False),
    ("five incidents", "rebound", 5, "random", False),
    ("no hidden cause", "none", 20, "random", False),
)


def exact(name: str) -> bool:
    return name.startswith("isolated -> any neighbour ->")


def two_hops(system: CompiledSystem) -> Mechanism:
    """Overload two links away from an isolated node, never one: no sentence of the language says
    this. Its total hazard equals that of rebound 3 on the same system."""
    near = neighbours(system)
    far = ((near @ near) > 0).astype(F32) * (1 - near) * (1 - np.eye(system.n, dtype=F32))
    strength = LEVELS["rebound"][2] * near.sum() / max(far.sum(), 1.0)
    return replace(Mechanism.none(system.n), rebound=(F32(strength) * far).astype(F32))


def loss(
    config: MissionConfig, truth: Mechanism, system: CompiledSystem, belief: Mechanism
) -> float:
    m = Believer(
        config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}),
        truth,
        system,
        belief,
    )
    m.start()
    return m.result.loss


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    truths = {
        "rebound": true_cause("rebound", 3, compiled, seed),
        "two hops": two_hops(compiled),
        "none": none,
    }
    fixed = {
        name: {
            "waiting": waiting(config, cause, usual),
            "naive": loss(config, cause, usual, none),
            "reference": loss(config, cause, usual, cause),
        }
        for name, cause in truths.items()
    }
    rows = []
    for variant, truth, count, policy, removed in VARIANTS:
        data = past_incidents(
            config,
            truths[truth],
            count=count,
            act=policy != "none",
            policy="random" if policy == "none" else policy,
        )
        found, belief = search(usual, start.graph, data, KNOWN, exclude=exact if removed else None)
        rows.append(
            {"system": system, "seed": seed, "variant": variant, "found": found}
            | fixed[truth]
            | {"search": loss(config, truths[truth], usual, belief)}
        )
    return rows


def report(rows: list[dict[str, object]]) -> str:
    systems = sorted({str(r["system"]) for r in rows})
    lines = [
        f"{len(systems)} systems; systems are the unit (mean ± 95% half-width over systems)",
        f"{'variant':28}{'search - informed':>20}{'search - waiting':>20}{'recovered':>11}"
        f"{'found the exact cause':>23}{'found nothing':>15}",
    ]
    for variant, truth, *_ in VARIANTS:
        part = [r for r in rows if r["variant"] == variant]
        gap = interval(
            np.array(
                list(by_system(part, lambda r: float(r["search"]) - float(r["reference"])).values())
            )
        )  # type: ignore[arg-type]
        harm = interval(
            np.array(
                list(by_system(part, lambda r: float(r["search"]) - float(r["waiting"])).values())
            )
        )  # type: ignore[arg-type]
        lost = by_system(part, lambda r: float(r["naive"]) - float(r["reference"]))  # type: ignore[arg-type]
        kept = by_system(part, lambda r: float(r["naive"]) - float(r["search"]))  # type: ignore[arg-type]
        recovered = (
            sum(kept.values()) / max(sum(lost.values()), 1e-9) if truth != "none" else float("nan")
        )
        exact_share = np.mean([exact(str(r["found"])) for r in part])
        nothing = np.mean([r["found"] == "none" for r in part])
        lines.append(
            f"{variant:28}{gap[0]:+10.4f} ±{gap[1]:7.4f}{harm[0]:+10.4f} ±{harm[1]:7.4f}"
            f"{recovered:11.2f}{exact_share:23.2f}{nothing:15.2f}"
        )
    best = [r for r in rows if r["variant"] == "best case"]
    lost = interval(
        np.array(
            list(by_system(best, lambda r: float(r["naive"]) - float(r["reference"])).values())
        )
    )  # type: ignore[arg-type]
    lines.append(f"trusting the map minus informed, rebound 3: {lost[0]:+.4f} ± {lost[1]:.4f}")
    outside = [r for r in rows if r["variant"] == "cause outside the language"]
    lost_o = by_system(outside, lambda r: float(r["naive"]) - float(r["reference"]))  # type: ignore[arg-type]
    kept_o = by_system(outside, lambda r: float(r["naive"]) - float(r["search"]))  # type: ignore[arg-type]
    share = sum(kept_o.values()) / max(sum(lost_o.values()), 1e-9)
    lines.append(
        f"MARK: cause outside the language, recovered share {share:.2f}: "
        f"{'MET' if share >= 0.5 else 'NOT MET'} (at least 0.50)"
    )
    nothing = [r for r in rows if r["variant"] == "no hidden cause"]
    lines.append(
        "found with no hidden cause: "
        + ", ".join(
            f"{k} {v}"
            for k, v in sorted(
                {
                    f: sum(r["found"] == f for r in nothing)
                    for f in {str(r["found"]) for r in nothing}
                }.items(),
                key=lambda x: -x[1],
            )[:5]
        )
    )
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
        print(report(read(sys.argv[2] if len(sys.argv) > 2 else "judgement")))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "check")
