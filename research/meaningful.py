"""Hidden causes with a meaning, written by agents that never saw this code.

Is there room left for a reader who knows what the parts *are*, once a systematic search has learned
what it can from past incidents? The plan and the marks are in docs/meaningful-causes.md.

Usage: python research/meaningful.py PART, where PART is "check", "development" or "judgement".
"""

from __future__ import annotations

import copy
import csv
import json
import os
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from incidents import FAMILIES, MIN_GAIN, Fit, calibrated, language, learn_sentence, past_incidents
from scipy.stats import t as student
from wrong_simulator import UNCERTAINTY, mission

from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem, Edge, Node, SystemGraph
from adie.core.rng import stream
from adie.runtime.mission import Mission, MissionConfig

BANK = Path(__file__).parent / "meaningful" / "systems"
OUT = Path(__file__).parents[1] / "results" / "meaningful"
SEEDS = {"check": (92_900, 1), "development": (92_000, 2), "judgement": (93_000, 10)}
#: Exploratory parts, run after the judgement and reported as such. They use no new seeds.
EXPLORE = {"calibrated": "judgement", "stronger": "development"}
STRONGER = 3.0  # hazards of every hidden cause, times this, in the "stronger" part

#: How the words of a cause become numbers. Fixed before any simulation was run.
RATE = {"rare": 0.006, "occasional": 0.02, "frequent": 0.06}  # chance per step of a shared strike
IMPACT = {"mild": 0.6, "serious": 1.2, "severe": 2.4}  # hazard on the members of a struck group
LINK = {"mild": 0.1, "serious": 0.25, "severe": 0.5}  # hazard from a failed origin
REBOUND = {"mild": 0.05, "serious": 0.15, "severe": 0.4}  # hazard while the origin is isolated
OFTEN = {"rare": 0.5, "occasional": 1.0, "frequent": 1.5}  # scales chains and responses
MAX_CAUSES = 4  # the search adds at most this many causes
ARMS = ("waiting", "naive", "search", "informed")


def bank() -> list[dict]:
    """Every system of the bank, with who wrote it and a stable key."""
    out = []
    for path in sorted(BANK.glob("*.json")):
        batch = json.loads(path.read_text(encoding="utf-8"))
        for i, system in enumerate(batch["systems"]):
            out.append(system | {"key": f"{path.stem}-{i + 1}", "author": batch["model"]})
    return out


def kind_of(part: str) -> str:
    """The kind a map would record, read from the id alone: its first word.

    Ids such as ``pump-station-2`` or ``wtp-north`` start with what the part is and end with which
    one it is. Digits are dropped.
    """
    words = [w for w in re.split(r"[-_]", part.lower()) if w and not w.isdigit()]
    return re.sub(r"\d+$", "", words[0]) if words else part


def to_graph(system: dict) -> SystemGraph:
    """The map: parts and dependencies as written, parameters drawn once per system."""
    rng = stream(zlib.crc32(system["key"].encode()), "map")
    nodes, edges, known = [], {}, {p["id"] for p in system["parts"]}
    for p in system["parts"]:
        nodes.append(
            Node(
                id=p["id"],
                name=p["id"],
                kind=kind_of(p["id"]),
                criticality=round(float(rng.uniform(0.3, 0.9)), 4),
                hazard=round(float(rng.uniform(0.002, 0.008)), 5),
                vulnerability=round(float(rng.uniform(0.8, 1.2)), 4),
                recovery=round(float(rng.uniform(0.05, 0.15)), 4),
                cost_factor=round(float(rng.uniform(0.8, 1.2)), 4),
            )
        )
    for p in system["parts"]:
        for d in p.get("depends_on", []):
            if d in known and d != p["id"] and (d, p["id"]) not in edges:
                edges[d, p["id"]] = Edge(
                    source=d,
                    target=p["id"],
                    propagation=round(float(rng.uniform(0.1, 0.3)), 4),
                    dependency=round(float(rng.uniform(0.3, 0.7)), 4),
                )
    return SystemGraph(
        name=system["name"],
        domain="custom",
        nodes=nodes,
        edges=list(edges.values()),
        metadata={"author": system["author"], "about": system.get("domain", "")},
    )


def combine(a: Mechanism, b: Mechanism) -> Mechanism:
    """Both mechanisms at once: hazards add up and groups are kept apart."""
    return Mechanism(
        links=(a.links + b.links).astype(F32),
        members=np.concatenate([a.members, b.members]).astype(F32),
        rate=np.concatenate([a.rate, b.rate]).astype(F32),
        impact=np.concatenate([a.impact, b.impact]).astype(F32),
        rebound=(a.rebound + b.rebound).astype(F32),
        strain=(a.strain + b.strain).astype(F32),
    )


def true_cause(system: dict, compiled: CompiledSystem, scale: float = 1.0) -> Mechanism:
    """The hidden causes as the world applies them, by the fixed table above."""
    n, out = compiled.n, Mechanism.none(compiled.n)
    for cause in system["causes"]:
        parts = [compiled.index[p] for p in cause["parts"] if p in compiled.index]
        if len(parts) < 2:
            continue
        severity, frequency = cause["severity"], cause["frequency"]
        none = Mechanism.none(n)
        if cause["shape"] == "together":
            members = np.zeros((1, n), F32)
            members[0, parts] = 1
            part = replace(
                none,
                members=members,
                rate=np.array([RATE[frequency]], F32),
                impact=np.array([IMPACT[severity] * scale], F32),
            )
        else:
            square = np.zeros((n, n), F32)
            table = LINK if cause["shape"] == "chain" else REBOUND
            strength = table[severity] * OFTEN[frequency] * scale
            square[parts[0], parts[1:]] = strength
            field = "links" if cause["shape"] == "chain" else "rebound"
            part = replace(none, **{field: square})
        out = combine(out, part)
    return out


def conditioned(fit: Fit, m: Mechanism) -> Fit:
    """The same fit, with ``m`` counted as known, so a new cause explains what is left."""
    out = copy.copy(fit)
    out.mapped = fit.mapped + fit.unmapped(m) + fit._strike_hazard(m)
    return out


def search_many(system: CompiledSystem, graph: SystemGraph, data, most: int = MAX_CAUSES):  # type: ignore[no-untyped-def]
    """Forward selection over the families and the language, each step judged on held-out incidents.

    A cause is added while the best candidate adds at least as much held-out log-likelihood as the
    single-cause search demands, and each is fitted on top of those already chosen.
    """
    half = np.arange(len(data.before)) % 2 == 0
    folds = [(data.part(half), data.part(~half)), (data.part(~half), data.part(half))]
    fits = [(Fit(system, train), Fit(system, test)) for train, test in folds]
    makers = dict(FAMILIES)
    for name, (trigger, matrix) in language(system, graph).items():
        makers[name] = partial(learn_sentence, trigger=trigger, matrix=matrix)
    bar = MIN_GAIN + np.log(len(makers))
    none = Mechanism.none(system.n)

    def score(per_fold: list[Mechanism]) -> float:
        return sum(
            test.log_likelihood(train.rates(m, rounds=12), m)
            for (train, test), m in zip(fits, per_fold, strict=True)
        )

    current, chosen = [none, none], []
    reference = score(current)
    for _ in range(most):
        tried = {}
        for name, make in makers.items():
            if name in chosen:
                continue
            per_fold = [
                combine(m, make(conditioned(train, m)))
                for (train, _), m in zip(fits, current, strict=True)
            ]
            tried[name] = (score(per_fold) - reference, per_fold)
        best = max(tried, key=lambda k: tried[k][0])
        gain, per_fold = tried[best]
        if gain < bar:
            break
        chosen.append(best)
        current, reference = per_fold, reference + gain
    full, found = Fit(system, data), none
    for name in chosen:
        found = combine(found, makers[name](conditioned(full, found)))
    return chosen, found


def worlds(part: str) -> list[tuple[int, int]]:
    first, count = SEEDS[part]
    return [(i, first + s) for i in range(len(bank())) for s in range(count)]


def run(job: tuple[int, int], part: str = "") -> dict[str, object]:
    index, seed = job
    system = bank()[index]
    graph = to_graph(system)
    rng = stream(seed, "start", system["key"])
    start_ids = [
        graph.nodes[int(k)].id
        for k in rng.choice(len(graph.nodes), max(2, round(len(graph.nodes) / 15)), replace=False)
    ]
    config = MissionConfig(
        graph=graph, initial_failures=start_ids, uncertainty=UNCERTAINTY, seed=seed
    )
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    truth = true_cause(system, compiled, STRONGER if part == "stronger" else 1.0)
    data = past_incidents(config, truth)
    fit, none = Fit(usual, data), Mechanism.none(compiled.n)
    if part == "calibrated":  # where does the search's loss come from: rates or causes?
        return {
            "system": system["key"],
            "seed": seed,
            "calibrated": mission(config, truth, calibrated(fit, none), none).loss,
        }
    chosen, found = search_many(usual, graph, data)
    row: dict[str, object] = {
        "system": system["key"],
        "domain": system.get("domain", ""),
        "author": system["author"],
        "seed": seed,
        "nodes": compiled.n,
        "causes": len(system["causes"]),
        "found": " | ".join(chosen) or "none",
        "waiting": mission(config, truth, usual, none, "noop").loss,
        "naive": mission(config, truth, usual, none).loss,
        "search": mission(config, truth, calibrated(fit, found), found).loss,
        "informed": mission(config, truth, calibrated(fit, truth), truth).loss,
    }
    return row


def interval(x: np.ndarray) -> tuple[float, float, float]:
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def report(rows: list[dict[str, object]]) -> str:
    """Per system first, so that the units of the intervals are independent systems."""
    systems = sorted({str(r["system"]) for r in rows})

    def per_system(arm: str, reference: str = "informed") -> np.ndarray:
        return np.array(
            [
                np.mean([float(r[arm]) - float(r[reference]) for r in rows if r["system"] == s])  # type: ignore[arg-type]
                for s in systems
            ]
        )

    lines = [f"{len(systems)} systems, {len(rows)} worlds\n"]
    lines.append(
        "Mean loss: " + "  ".join(f"{a} {np.mean([float(r[a]) for r in rows]):.4f}" for a in ARMS)
    )  # type: ignore[arg-type]
    lines.append("\nLoss above informed, per system (95% t-interval over systems)")
    for arm in ("waiting", "naive", "search"):
        m, lo, hi = interval(per_system(arm))
        lines.append(f"  {arm:8} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    gap, left = per_system("naive"), per_system("search")
    if gap.mean() > 0:
        lines.append(
            f"\nShare of the gap the search closes: {(gap.mean() - left.mean()) / gap.mean():.0%}"
        )
    found = sum(r["found"] != "none" for r in rows)
    lines.append(f"Worlds where the search added at least one cause: {found} of {len(rows)}")
    return "\n".join(lines)


def main(part: str) -> list[dict[str, object]]:
    jobs = worlds(EXPLORE.get(part, part))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        rows = list(pool.map(partial(run, part=part), jobs, chunksize=1))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if part != "calibrated":
        print(report(rows))
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "check")
