"""Do simple remedies for a wrong simulator do better than picking one cause?

Reviews of the paper asked for the remedies its related work names: averaging over the causes that
the incidents support, planning against all of them at once, and refusing actions that some
plausible cause says are harmful. This study adds them to the six variants of the isolation-repair
study (research/isolation_repair.py, docs/isolation-repair.md), on the same six grids, with new
seeds. It also adds a rule written by hand for the hidden cause of three variants: never isolate a
bus next to a generator.

The plausible causes of a world are no cause and the ``TOP`` causes of the search's language with
the highest held-out log-likelihood gain over no cause.

    averaged   one simulator whose hazards are the plausible causes', weighted by
               exp(held-out gain), no cause included with weight exp(0)
    union      one simulator with every plausible cause with a positive gain added together
    gate       plans with the search's choice, then removes actions one at a time while that
               lowers the worst mean loss over no cause and the plausible causes with a
               positive gain
    rule       plans with no cause, then drops isolations of buses next to a generator

The study was not registered in advance. Its analyses are those of :func:`report`, written before
the evaluation seeds were run.

Usage:
    python research/baselines.py PART           PART is a key of SEEDS
    python research/baselines.py report PART    print the report of a finished part
"""

from __future__ import annotations

import copy
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from direction import (
    AUDIT_SIMS,
    UNCERTAINTY,
    by_system,
    interval,
    no_isolation,
    provenance,
    waiting,
)
from generality import configuration as grid_configuration
from incidents import MIN_GAIN, Fit, neighbours, past_incidents, scores
from isolation_repair import KNOWN, MARKED, SYSTEMS, VARIANTS, causes, generators, plan
from wrong_simulator import Believer

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "baselines"
SEEDS = {"check": (92_400, 1), "development": (92_410, 3), "evaluation": (95_100, 30)}
TOP = 3
ARMS = ("search", "averaged", "union", "gate", "rule")


def combine(mechanisms: list[Mechanism], weights: list[float]) -> Mechanism:
    """Hazards add up, so a weighted sum of causes is a cause; groups are kept side by side."""
    n = mechanisms[0].links.shape[0]
    out = Mechanism.none(n)

    def total(field: str) -> np.ndarray:
        parts = [w * getattr(m, field) for m, w in zip(mechanisms, weights, strict=True)]
        return np.sum(parts, axis=0).astype(F32)

    return Mechanism(
        links=total("links"),
        members=np.concatenate([out.members] + [m.members for m in mechanisms]).astype(F32),
        rate=np.concatenate([out.rate] + [m.rate for m in mechanisms]).astype(F32),
        impact=np.concatenate(
            [out.impact] + [w * m.impact for m, w in zip(mechanisms, weights, strict=True)]
        ).astype(F32),
        rebound=total("rebound"),
        strain=total("strain"),
    )


def plausible(
    system: CompiledSystem, graph, data
) -> tuple[list[tuple[str, float, Mechanism]], str, Mechanism]:  # type: ignore[no-untyped-def]
    """The ``TOP`` causes with the highest gain, fitted on all incidents, and the search's pick."""
    gains, makers = scores(system, graph, data, KNOWN)
    top = sorted(gains, key=lambda k: -gains[k])[:TOP]
    fit = Fit(system, data)
    fitted = [(name, gains[name], makers[name](fit)) for name in top]
    best = top[0]
    if gains[best] < MIN_GAIN + np.log(len(makers)):
        return fitted, "none", Mechanism.none(system.n)
    return fitted, best, fitted[0][2]


class Gated(Believer):
    """Plans with its belief, then removes actions while that lowers the worst plausible loss."""

    def __init__(self, config, truth, system, believed, models: list[Mechanism]) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, truth, system, believed)
        self.models = models
        self.isolations = 0
        self.removed = 0

    def worst(self, plans: list[list[Action]]) -> list[float]:
        ctx = self.context
        assert ctx is not None
        worst = [-np.inf] * len(plans)
        for m in self.models:
            sim = copy.copy(ctx.simulator)
            sim._cache, sim._noise = {}, {}
            sim.mechanism = m
            values = sim.evaluate(plans, AUDIT_SIMS, channel="gate")
            worst = [max(w, v.loss_mean) for w, v in zip(worst, values, strict=True)]
        return worst

    def execute(self, plan: list[Action]) -> None:
        current = list(plan)
        while current:
            options = [current[:k] + current[k + 1 :] for k in range(len(current))]
            values = self.worst([current, *options])
            best = int(np.argmin(values[1:]))
            if values[1 + best] >= values[0]:
                break
            current = options[best]
            self.removed += 1
        self.isolations += sum(a.type is ActionType.ISOLATE for a in current)
        super().execute(current)


class Ruled(Believer):
    """Drops the isolation of any bus next to a generator."""

    def __init__(self, config, truth, system, believed, banned: set[str]) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, truth, system, believed)
        self.banned = banned
        self.isolations = 0

    def execute(self, plan: list[Action]) -> None:
        kept = [a for a in plan if not (a.type is ActionType.ISOLATE and a.target in self.banned)]
        self.isolations += sum(a.type is ActionType.ISOLATE for a in kept)
        super().execute(kept)


def special(
    cls, config: MissionConfig, truth: Mechanism, system, belief, extra
) -> tuple[float, int]:  # type: ignore[no-untyped-def]
    m = cls(
        config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}),
        truth,
        system,
        belief,
        extra,
    )
    m.start()
    return m.result.loss, m.isolations


def near_generators(config: MissionConfig, system: CompiledSystem) -> set[str]:
    near = neighbours(system) @ generators(config) > 0
    ids = [n.id for n in config.graph.nodes]  # type: ignore[union-attr]
    return {ids[i] for i in np.flatnonzero(near)}


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = grid_configuration(system, UNCERTAINTY, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    truths = causes(config, compiled, seed)
    banned = near_generators(config, compiled)
    fixed: dict[str, dict[str, float]] = {}
    for name in {v[1] for v in VARIANTS}:
        truth = truths[name]
        naive, naive_iso = plan(config, truth, usual, none)
        reference, reference_iso = plan(config, truth, usual, truth)
        rule, rule_iso = special(Ruled, config, truth, usual, none, banned)
        fixed[name] = {
            "waiting": waiting(config, truth, usual),
            "naive": naive,
            "reference": reference,
            "never": plan(no_isolation(config), truth, usual, none)[0],
            "rule": rule,
            "naive_isolations": naive_iso,
            "reference_isolations": reference_iso,
            "rule_isolations": rule_iso,
        }
    rows = []
    for variant, name, policy in VARIANTS:
        truth = truths[name]
        data = past_incidents(config, truth, policy=policy)
        top, found, belief = plausible(usual, start.graph, data)
        gains = [g for _, g, _ in top]
        mechs = [m for _, _, m in top]
        weights = np.exp(np.array([0.0, *gains]) - max(0.0, *gains))
        weights = weights / weights.sum()
        averaged = combine([none, *mechs], list(weights))
        supported = [m for m, g in zip(mechs, gains, strict=True) if g > 0]
        union = combine(supported or [none], [1.0] * max(1, len(supported)))
        search_loss, search_iso = plan(config, truth, usual, belief)
        averaged_loss, averaged_iso = plan(config, truth, usual, averaged)
        union_loss, union_iso = plan(config, truth, usual, union)
        gate_loss, gate_iso = special(Gated, config, truth, usual, belief, [none, *supported])
        rows.append(
            {"system": system, "seed": seed, "variant": variant, "found": found}
            | {"top": " | ".join(f"{n} {g:.1f}" for n, g, _ in top)}
            | fixed[name]
            | {
                "search": search_loss,
                "averaged": averaged_loss,
                "union": union_loss,
                "gate": gate_loss,
                "search_isolations": search_iso,
                "averaged_isolations": averaged_iso,
                "union_isolations": union_iso,
                "gate_isolations": gate_iso,
            }
        )
    return rows


# --- analysis --------------------------------------------------------------------------------


def report(rows: list[dict[str, object]]) -> str:
    def f(a: str, b: str):  # type: ignore[no-untyped-def]
        return lambda r: float(r[a]) - float(r[b])

    systems = sorted({str(r["system"]) for r in rows})
    lines = [
        f"{len(systems)} systems; mean ± 95% half-width over systems; loss minus the reference",
        f"{'variant':50}" + "".join(f"{a:>17}" for a in ("naive", "never", *ARMS)),
    ]
    for variant, *_ in VARIANTS:
        part = [r for r in rows if r["variant"] == variant]
        cells = []
        for arm in ("naive", "never", *ARMS):
            m, h, _ = interval(np.array(list(by_system(part, f(arm, "reference")).values())))
            cells.append(f"{m:+9.4f} ±{h:6.4f}")
        lines.append(f"{variant:50}" + "".join(cells))
    lines.append("")
    lines.append(
        "Each arm minus never isolating, and minus the search (systems as unit, p two-sided)"
    )
    for variant, *_ in VARIANTS:
        part = [r for r in rows if r["variant"] == variant]
        lines.append(f"  {variant}{'  (marked before)' if variant in MARKED else ''}")
        for arm in ARMS:
            a = interval(np.array(list(by_system(part, f(arm, "never")).values())))
            b = interval(np.array(list(by_system(part, f(arm, "search")).values())))
            iso = np.mean([float(r[f"{arm}_isolations"]) for r in part])  # type: ignore[arg-type]
            lines.append(
                f"    {arm:9} - never {a[0]:+.4f} ±{a[1]:.4f} p={a[2]:.3f}"
                f"   - search {b[0]:+.4f} ±{b[1]:.4f} p={b[2]:.3f}   isolations {iso:.2f}"
            )
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    text = ("system", "variant", "found", "top")
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (v if k in text else float(v)) for k, v in r.items()} for r in csv.DictReader(f)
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
