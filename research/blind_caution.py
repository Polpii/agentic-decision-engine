"""Does the probe's self-check carry information, or is any caution as good?

The cautious-start study (research/cautious.py, docs/cautious.md) found that probing one isolation
and stopping when the self-check exceeds the believed gain removes most of the harm of an error the
plan triggers. Its reviews asked whether the self-check is what helps, or only the stopping: a rule
that stops as often, at random, might do as well. They also asked for cautious methods from the
literature. This study answers both on new worlds, and replicates the probe.

Blind controls. A random stop is independent of the world, so its expected loss in a world is a
mixture of deterministic arms: with ``P(T)`` the probability of stopping at step ``T``,

    E[loss] = sum_T P(T) * loss(stop at T) + (1 - sum_T P(T)) * loss(start)

where ``stop at T`` is the cautious start with isolation forbidden from step ``T`` on. The study
runs those arms; :func:`report` builds two random controls from them, without sampling noise:

    matched    stops at the probe's rate and times in the other worlds of the same system and
               condition; it knows the condition, which no blind rule does, so it is the harder
               control
    pooled     stops at the probe's rate and times in the other worlds of the same system, pooled
               over conditions

Cautious methods from the literature, each a change to the greedy search:

    penalty    an isolation must be believed to save ``λ`` more than it costs (a fixed price on
               leaving the baseline, as behaviour-regularised and conservative methods do);
               four prices, chosen on the check seed to span from the search (0.94 isolations
               per mission with no error) to almost never isolating (0.03)
    confident  the search adds an action only if its simulated improvement exceeds ``z`` paired
               standard errors (high-confidence improvement over the baseline, in the spirit of
               HCPI and SPIBB); z = 1.645 and 3.09, one-sided 5% and 0.1%
    capped     at most one isolation per decision

The search's objective already weighs the tail of the loss (CVaR) and draws the simulator's
parameters from a prior, so it already holds the usual answers to parametric uncertainty.

The probe is run with its rule (stop when check > gain) and with margins of one half and two
(check > gain / 2, check > 2 gain), a sensitivity analysis of the one choice in the rule.

The study was not registered in advance. Its planned comparisons are :data:`PLANNED`, written,
with the rest of :func:`report`, before the evaluation seeds were run; the three prices of the
penalty were chosen on the check seed only. No development seeds were used.

Usage:
    python research/blind_caution.py PART           PART is a key of SEEDS
    python research/blind_caution.py report PART    print the report of a finished part
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from cautious import SYSTEMS, Cautious, Probe, Start, configuration, limit
from decomposition import ERRORS
from direction import BANK, by_system, holm, interval, no_isolation, provenance, waiting
from wrong_simulator import true_cause

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.montecarlo import PlanEvaluation
from adie.runtime.mission import Mission, MissionConfig
from adie.strategies.base import DecisionContext
from adie.strategies.classical import REFINE_SIMS, GreedyMonteCarlo, screen

OUT = Path(__file__).parents[1] / "results" / "blind-caution"
SEEDS = {"check": (98_300, 1), "evaluation": (98_000, 20)}
#: Steps at which the blind arms stop isolating: the decisions after the first.
STOPS = (6, 12, 18)
#: Prices of an isolation for the penalty arms, in units of mission loss (chosen on the check seed).
PRICES = (0.002, 0.005, 0.01, 0.02)
#: Paired standard errors an improvement must exceed for the confident arms.
CONFIDENCE = (1.645, 3.09)
#: The probe's margins: stop when the self-check exceeds the believed gain times this.
MARGINS = (1.0, 0.5, 2.0)


def isolations(plan: tuple[Action, ...] | list[Action]) -> int:
    return sum(a.type is ActionType.ISOLATE for a in plan)


def guarded_greedy(
    ctx: DecisionContext,
    score: Callable[[PlanEvaluation], float],
    accept: Callable[[PlanEvaluation, PlanEvaluation], bool],
    shortlist: int = 12,
) -> PlanEvaluation:
    """The greedy search of adie.strategies.classical, with its own score and acceptance test.

    With ``score`` the objective and ``accept`` always true, it is the search."""
    _, singles = screen(ctx)
    pool = [e.actions[0] for e in sorted(singles, key=score)[:shortlist]]
    (best,) = ctx.simulator.evaluate([[]], REFINE_SIMS)
    while True:
        used = {a.target for a in best.actions}
        options = [[*best.actions, a] for a in pool if a.target not in used]
        options = [plan for plan in options if ctx.fits(plan)]
        if not options:
            return best
        challenger = min(ctx.simulator.evaluate(options, REFINE_SIMS), key=score)
        if score(challenger) >= score(best) or not accept(challenger, best):
            return best
        best = challenger


class Penalized(GreedyMonteCarlo):
    def __init__(self, price: float) -> None:
        self.price = price

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        return guarded_greedy(
            ctx, lambda e: e.objective + self.price * isolations(e.actions), lambda c, b: True
        )


class Confident(GreedyMonteCarlo):
    def __init__(self, z: float) -> None:
        self.z = z

    def plan(self, ctx: DecisionContext) -> PlanEvaluation:
        def accept(challenger: PlanEvaluation, best: PlanEvaluation) -> bool:
            gain = best.objective - challenger.objective
            return gain > self.z * challenger.paired_stderr(best)

        return guarded_greedy(ctx, lambda e: e.objective, accept)


class Stopped(Start):
    """The cautious start, with isolation forbidden from step ``at`` on."""

    at = STOPS[0]

    def execute(self, plan: list[Action]) -> None:
        super().execute(plan)
        if self.world.t >= self.at:
            self.config = no_isolation(self.config)


class Guarded(Cautious):
    """The search, with another strategy in place of the greedy search."""

    def __init__(self, config, truth, system, believed, strategy):  # type: ignore[no-untyped-def]
        super().__init__(config, truth, system, believed)
        self.strategy = strategy


def play(m: Cautious) -> dict[str, float]:
    m.start()
    return {"loss": m.result.loss} | m.record


def arms(config: MissionConfig, truth, system, believed) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """Every arm on one world, flat."""
    cfg = config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True})
    out: dict[str, float] = {}

    def keep(name: str, m: Cautious) -> None:
        r = play(m)
        out[name] = r["loss"]
        out[f"{name}_isolations"] = r["isolations"]
        if name.startswith("probe"):
            out[f"{name}_stopped_at"] = r["stopped_at"]

    keep("search", Cautious(cfg, truth, system, believed))
    keep("start", Start(cfg, truth, system, believed))
    for margin in MARGINS:
        name = "probe" if margin == 1.0 else f"probe_x{margin:g}"
        keep(name, type("M", (Probe,), {"margin": margin})(cfg, truth, system, believed))
    for at in STOPS:
        keep(f"stop{at}", type("S", (Stopped,), {"at": at})(cfg, truth, system, believed))
    keep("capped", Cautious(limit(cfg, 1), truth, system, believed))
    for i, price in enumerate(PRICES):
        keep(f"penalty{i + 1}", Guarded(cfg, truth, system, believed, Penalized(price)))
    for i, z in enumerate(CONFIDENCE):
        keep(f"confident{i + 1}", Guarded(cfg, truth, system, believed, Confident(z)))
    keep("never", Cautious(no_isolation(cfg), truth, system, believed))
    return out


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    """One world: no error, then each cause missing and phantom, all at full strength."""
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    clean_wait = waiting(config, none, usual)
    base = {"system": system, "family": "written" if system in BANK else "eight", "seed": seed}
    rows = [
        base
        | {"error": "none", "direction": "none", "waiting": clean_wait}
        | arms(config, none, usual, none)
    ]
    for error in ERRORS:
        cause = true_cause(error, 3, compiled, seed)
        rows.append(
            base
            | {"error": error, "direction": "missing", "waiting": waiting(config, cause, usual)}
            | arms(config, cause, usual, none)
        )
        rows.append(
            base
            | {"error": error, "direction": "phantom", "waiting": clean_wait}
            | arms(config, none, usual, cause)
        )
    return rows


# --- analysis --------------------------------------------------------------------------------


def v(r: dict[str, object], key: str) -> float:
    return float(r[key])  # type: ignore[arg-type]


def label(r: dict[str, object]) -> str:
    return "no error" if r["error"] == "none" else f"{r['direction']} {r['error']}"


def stop_shares(part: list[dict[str, object]], probe: str) -> dict[int, float]:
    """Share of the worlds of ``part`` where ``probe`` stopped at each step of STOPS."""
    at = [v(r, f"{probe}_stopped_at") for r in part]
    return {s: float(np.mean([a == s for a in at])) for s in STOPS}


def add_controls(rows: list[dict[str, object]], probe: str = "probe") -> None:
    """Add the expected losses of the two random controls of ``probe`` to each row.

    The rates and times of stopping of a world's controls are those of the probe in the *other*
    worlds of the same system (and condition, for the matched control), so that no control reads the
    world it is applied to."""
    for system in {str(r["system"]) for r in rows}:
        mine = [r for r in rows if r["system"] == system]
        for r in mine:
            others = [o for o in mine if o["seed"] != r["seed"]]
            same = [o for o in others if label(o) == label(r)]
            for key, part in (("matched", same), ("pooled", others)):
                shares = stop_shares(part, probe) if part else dict.fromkeys(STOPS, 0.0)
                loss = sum(p * v(r, f"stop{s}") for s, p in shares.items())
                r[f"{key}_{probe}"] = loss + (1 - sum(shares.values())) * v(r, "start")


ARMS = (
    "search",
    "start",
    "probe",
    "matched_probe",
    "pooled_probe",
    "capped",
    "penalty1",
    "penalty2",
    "penalty3",
    "penalty4",
    "confident1",
    "confident2",
    "never",
)
CONDITIONS = ["no error"] + [f"{d} {e}" for e in ERRORS for d in ("missing", "phantom")]

#: The comparisons written before the evaluation run, Holm over all. The first three ask whether
#: the self-check chooses where to stop better than chance at the same rate and times, where the
#: plan triggers the error, where it guards against a phantom, and where nothing is hidden; the
#: account of the paper predicts a gain only in the first. The last two replicate the cautious-start
#: study.
PLANNED = (
    ("missing rebound", "probe", "matched_probe"),
    ("phantom remote", "probe", "matched_probe"),
    ("no error", "probe", "matched_probe"),
    ("missing rebound", "probe", "search"),
    ("missing rebound", "probe", "capped"),
)


def difference(part: list[dict[str, object]], a: str, b: str) -> tuple[float, float, float]:
    return interval(np.array(list(by_system(part, lambda r: v(r, a) - v(r, b)).values())))


def table(rows: list[dict[str, object]], title: str, arms: tuple[str, ...]) -> list[str]:
    systems = sorted({str(r["system"]) for r in rows})
    lines = [f"{title}: {len(systems)} systems; arm minus doing nothing, mission loss", ""]
    lines.append(f"  {'condition':16}{'nothing':>9}" + "".join(f"{a:>17}" for a in arms))
    for name in CONDITIONS:
        part = [r for r in rows if label(r) == name]
        if not part:
            continue
        wait = float(np.mean(list(by_system(part, lambda r: v(r, "waiting")).values())))
        cells = [difference(part, a, "waiting") for a in arms]
        lines.append(
            f"  {name:16}{wait:9.4f}" + "".join(f"{m:+8.4f} ±{h:6.4f}" for m, h, _ in cells)
        )
    return lines


def frontier(rows: list[dict[str, object]], title: str) -> list[str]:
    """Each cautious arm against the search: its price where nothing is hidden, what it saves
    where the plan triggers the error, and where it guards against a phantom."""
    lines = [f"{title}: arm minus search (mean over systems); isolations per mission", ""]
    named = {n: [r for r in rows if label(r) == n] for n in CONDITIONS}
    lines.append(
        f"  {'arm':16}{'no error':>12}{'miss. rebound':>15}{'phant. remote':>15}{'iso':>7}"
    )
    for arm in (*ARMS[1:], "probe_x0.5", "probe_x2"):
        cells = [difference(named[n], arm, "search")[0] for n in CONDITIONS[:1]]
        cells += [
            difference(named[n], arm, "search")[0] for n in ("missing rebound", "phantom remote")
        ]
        iso = f"{arm}_isolations"
        count = np.mean([v(r, iso) for r in named["no error"]]) if iso in rows[0] else float("nan")
        lines.append(f"  {arm:16}" + "".join(f"{c:+12.4f}  " for c in cells) + f"{count:6.2f}")
    return lines


def report(rows: list[dict[str, object]]) -> str:
    for probe in ("probe", "probe_x0.5", "probe_x2"):
        add_controls(rows, probe)
    named = {n: [r for r in rows if label(r) == n] for n in CONDITIONS}
    lines = ["Planned comparisons, all systems (mean ± 95% half-width, two-sided p, Holm)"]
    cells = [(c, a, b, *difference(named[c], a, b)) for c, a, b in PLANNED]
    for (c, a, b, m, h, p), q in zip(cells, holm([x[5] for x in cells]), strict=True):
        gaps = list(by_system(named[c], lambda r, a=a, b=b: v(r, a) - v(r, b)).values())
        lower, higher = sum(x < 0 for x in gaps), sum(x > 0 for x in gaps)
        lines.append(
            f"  {c:16} {a} - {b:14}{m:+8.4f} ±{h:7.4f}  p={p:.3f} Holm {q:.3f}"
            f"  systems lower {lower}, higher {higher}"
        )
    lines += ["", *table(rows, "All systems", ARMS)]
    for family, title in (("eight", "The eight systems"), ("written", "The written systems")):
        part = [r for r in rows if r["family"] == family]
        lines += ["", *table(part, title, ARMS)]
    lines += ["", *frontier(rows, "All systems")]
    for family, title in (("eight", "The eight systems"), ("written", "The written systems")):
        lines += ["", *frontier([r for r in rows if r["family"] == family], title)]
    lines += ["", "Sensitivity of the probe to its margin: probe minus its matched random control"]
    for probe in ("probe_x0.5", "probe", "probe_x2"):
        parts = []
        for name in ("missing rebound", "phantom remote", "no error"):
            m, h, p = difference(named[name], probe, f"matched_{probe}")
            parts.append(f"{name} {m:+.4f} ±{h:.4f} (p={p:.3f})")
        stop = [np.mean([v(r, f"{probe}_stopped_at") >= 0 for r in named[n]]) for n in CONDITIONS]
        lines.append(f"  {probe:11} " + "; ".join(parts))
        lines.append(
            "              stopped: "
            + ", ".join(f"{n} {s:.0%}" for n, s in zip(CONDITIONS, stop, strict=True))
        )
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    text = ("system", "family", "error", "direction")
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (x if k in text else float(x)) for k, x in r.items()} for r in csv.DictReader(f)
        ]


def main(part: str) -> None:
    first, count = SEEDS[part]
    jobs = [(s, first + i) for i in range(count) for s in SYSTEMS]
    workers = int(os.environ.get("ADIE_WORKERS", max(1, (os.cpu_count() or 2) * 5 // 8)))
    OUT.mkdir(parents=True, exist_ok=True)
    # Each finished world is written at once, so a run cut short resumes where it stopped;
    # every world is fixed by its system and seed, so resuming does not change any result.
    partial = OUT / f"{part}.partial.jsonl"
    done: dict[int, list[dict[str, object]]] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:  # a line cut off when the machine stopped
                    continue
                done[entry["job"]] = entry["rows"]
    # ADIE_JOBS=a:b runs only worlds a to b - 1, so that two machines can share a run; their partial
    # files are then joined, and a last run with nothing left to do writes the results.
    first_job, _, last_job = os.environ.get("ADIE_JOBS", f"0:{len(jobs)}").partition(":")
    share = range(int(first_job), int(last_job))
    todo = [i for i in share if i not in done]
    print(f"{len(done)} of {len(jobs)} worlds already done, {len(todo)} to run", flush=True)
    with (
        ProcessPoolExecutor(workers) as pool,  # fewer workers where memory is short
        partial.open("a", encoding="utf-8") as log,
    ):
        futures = {pool.submit(run, jobs[i]): i for i in todo}
        for future in as_completed(futures):
            i = futures[future]
            done[i] = future.result()
            log.write(json.dumps({"job": i, "rows": done[i]}) + "\n")
            log.flush()
            os.fsync(log.fileno())
    if len(done) < len(jobs):
        print(f"{len(done)} of {len(jobs)} worlds done; the results are written when all are")
        return
    rows = [r for i in range(len(jobs)) for r in done[i]]
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance(part, first, count, OUT)
    partial.unlink()
    print(report(read(part)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        print(report(read(sys.argv[2])))
    else:
        main(sys.argv[1])
