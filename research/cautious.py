"""Can a cautious first decision keep a wrong simulator from making planning worse than inaction?

The self-check of research/self_check.py sees the consequences of the planner's own actions, but
only after a decision period, by which time the isolations of the first decision have done most of
the damage. This study asks whether the planner can act on that signal before the damage: it
isolates at most one component until it has seen what an isolation does, then decides.

The rule for deciding has no free parameter. At a decision period where the planner isolated, its
believed gain is the forecast loss of doing nothing minus that of the plan, and the self-check is
the excess loss where the plan acts. When the error is one the plan triggers, the self-check
estimates the planner's optimism about that plan, so the true gain of the period is about the
believed gain minus the self-check (Proposition 1 of the paper, one period at a time). The rule
stops isolating once a period's self-check exceeds its believed gain, that is, once the observed
true gain of isolating is negative.

Arms, each on the same world:

    search   the greedy search, up to three isolations per decision (the default)
    rule     the search with the rule from the first decision on
    start    at most one isolation until one decision period with an isolation has been seen,
             then up to three, without the rule (caution alone)
    probe    the same start, with the rule (probe then commit)
    quick    the probe, with a first decision period of two steps instead of six and a second of
             four, so the rule reads the probe before most of its effect; it decides once more
             than the others (at steps 0, 2, 6, 12 and 18)
    capped   at most one isolation per decision throughout
    never    no isolation

Doing nothing is the reference. The account of Proposition 1 predicts that the rule can help against
an error the plan triggers (a missing rebound) and cannot against a phantom danger the plan guards
against (a phantom remote), whose optimism lies in the forecast of doing nothing, which the
self-check does not observe. Systems: the eight of the self-check study and the 24 written systems
of the direction study, where a phantom remote made planning worse than doing nothing.

The study was not registered in advance. Its analyses are those of :func:`report`, written before
the evaluation seeds were run. The quick probe and the budget of its decisions were added after a
timing run on three worlds; the one-seed check then showed that over two steps the believed gain is
so small that the rule stops on noise (half of the phantom-remote worlds). The rule was not changed,
and no development seeds were used.

Usage:
    python research/cautious.py PART           PART is a key of SEEDS
    python research/cautious.py report PART    print the report of a finished part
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
from decomposition import ERRORS
from decomposition import SYSTEMS as EIGHT
from decomposition import configuration as eight_configuration
from direction import BANK, by_system, holm, interval, no_isolation, provenance, waiting
from direction import configuration as bank_configuration
from self_check import Watched
from wrong_simulator import true_cause

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "cautious"
SEEDS = {"check": (97_300, 1), "evaluation": (97_000, 20)}
SYSTEMS = (*(s for s in EIGHT if s != "ieee14"), *BANK)
ARMS = ("search", "rule", "start", "probe", "quick", "capped", "never")
#: Lengths of the first two decision periods of the quick probe; later ones are the default.
QUICK = (2, 4)


def limit(config: MissionConfig, isolations: int) -> MissionConfig:
    limits = config.constraints.model_copy(update={"max_isolations": isolations})
    return config.model_copy(update={"constraints": limits})


class Cautious(Watched):
    """The search, with a cautious start, the stopping rule, both, or neither.

    ``record`` adds to the self-check's: the isolations of the mission, the step at which the rule
    stopped isolating (``-1`` if never) and the self-check and believed gain of the first period
    with an isolation (the probe).
    """

    probe = False  # at most one isolation until a period with an isolation has been seen
    rule = False  # stop isolating once a period's self-check exceeds its believed gain
    quick = False  # first decision periods of QUICK steps
    margin = 1.0  # the rule stops once the self-check exceeds the believed gain times this

    def __init__(
        self, config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
    ) -> None:
        super().__init__(config, truth, system, believed)
        self.full = self.config.constraints.max_isolations
        self.seen = False
        self.usual = self.config.epoch_len
        if self.probe:
            self.config = limit(self.config, min(1, self.full))
        if self.quick:
            self.config = self.config.model_copy(update={"epoch_len": QUICK[0]})
        self.record |= {"isolations": 0.0, "stopped_at": -1.0}
        self.record |= {"probe_check": 0.0, "probe_gain": 0.0}

    @property
    def epochs_left(self) -> int:
        """Periods left on the usual schedule, so that the budget of each decision is unchanged
        by the short periods of the quick probe."""
        return int(np.ceil((self.config.steps - self.world.t) / self.usual))

    def execute(self, plan: list[Action]) -> None:
        check, gain = self.record["self_check"], self.record["believed_epoch_gain"]
        isolations = sum(a.type is ActionType.ISOLATE for a in plan)
        self.record["isolations"] += isolations
        super().execute(plan)
        if self.quick:
            t = self.world.t
            length = QUICK[1] if t == QUICK[0] else self.usual
            self.config = self.config.model_copy(update={"epoch_len": length})
        if not isolations or self.record["stopped_at"] >= 0:
            return
        check = self.record["self_check"] - check
        gain = self.record["believed_epoch_gain"] - gain
        if not self.seen:
            self.record["probe_check"], self.record["probe_gain"] = check, gain
        if self.rule and check > self.margin * gain:
            self.record["stopped_at"] = float(self.world.t)
            self.config = no_isolation(self.config)
        elif self.probe and not self.seen:
            self.config = limit(self.config, self.full)
        self.seen = True


class Rule(Cautious):
    rule = True


class Start(Cautious):
    probe = True


class Probe(Cautious):
    probe = rule = True


class Quick(Probe):
    quick = True


def play(cls, config, truth, system, believed):  # type: ignore[no-untyped-def]
    m = cls(
        config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}),
        truth,
        system,
        believed,
    )
    m.start()
    return {"loss": m.result.loss} | m.record


def arms(config, truth, system, believed):  # type: ignore[no-untyped-def]
    """Every arm on one world, flat; the self-check and probe columns of the search and probe."""
    out: dict[str, float] = {}
    for name, cls, cfg in (
        ("search", Cautious, config),
        ("rule", Rule, config),
        ("start", Start, config),
        ("probe", Probe, config),
        ("quick", Quick, config),
        ("capped", Cautious, limit(config, 1)),
        ("never", Cautious, no_isolation(config)),
    ):
        r = play(cls, cfg, truth, system, believed)
        out[name] = r["loss"]
        out[f"{name}_isolations"] = r["isolations"]
        if name in ("rule", "probe", "quick"):
            out[f"{name}_stopped"] = float(r["stopped_at"] >= 0)
        if name in ("search", "probe", "quick"):
            out[f"{name}_self_check"] = r["self_check"]
            out[f"{name}_probe_check"] = r["probe_check"]
            out[f"{name}_probe_gain"] = r["probe_gain"]
    return out


def configuration(system: str, seed: int) -> MissionConfig:
    return bank_configuration(system, seed) if system in BANK else eight_configuration(system, seed)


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


def conditions(rows: list[dict[str, object]]) -> list[tuple[str, list[dict[str, object]]]]:
    out = []
    for error, direction in [("none", "none")] + [
        (e, d) for e in ERRORS for d in ("missing", "phantom")
    ]:
        part = [r for r in rows if r["error"] == error and r["direction"] == direction]
        if part:
            out.append((f"{direction} {error}" if error != "none" else "no error", part))
    return out


def difference(part: list[dict[str, object]], a: str, b: str) -> tuple[float, float, float]:
    return interval(np.array(list(by_system(part, lambda r: v(r, a) - v(r, b)).values())))


#: The comparisons written before the evaluation run, in the order of the report; Holm over all.
#: Each is (condition, arm, against). The first two test the method where the plan triggers the
#: error; the next two test the prediction that it cannot see a phantom danger; the last two price
#: the caution where nothing is hidden.
PLANNED = (
    ("missing rebound", "probe", "search"),
    ("missing rebound", "probe", "waiting"),
    ("phantom remote", "probe", "start"),
    ("phantom remote", "probe", "waiting"),
    ("no error", "probe", "search"),
    ("no error", "probe", "waiting"),
)


def table(rows: list[dict[str, object]], title: str) -> list[str]:
    """Each arm minus doing nothing, per condition, systems as the unit."""
    systems = sorted({str(r["system"]) for r in rows})
    lines = [f"{title}: {len(systems)} systems; arm minus doing nothing, mission loss", ""]
    head = f"  {'condition':16}{'nothing':>9}" + "".join(f"{a:>17}" for a in ARMS)
    lines.append(head)
    for name, part in conditions(rows):
        wait = float(np.mean(list(by_system(part, lambda r: v(r, "waiting")).values())))
        cells = []
        for arm in ARMS:
            m, h, _ = difference(part, arm, "waiting")
            cells.append(f"{m:+8.4f} ±{h:6.4f}")
        lines.append(f"  {name:16}{wait:9.4f}" + "".join(f"{c:>17}" for c in cells))
    lines += ["", "  isolations per mission, and share of worlds where the rule stopped isolating"]
    for name, part in conditions(rows):
        iso = [np.mean([v(r, f"{a}_isolations") for r in part]) for a in ARMS[:-1]]
        stop = [np.mean([v(r, f"{a}_stopped") for r in part]) for a in ("rule", "probe", "quick")]
        lines.append(
            f"  {name:16}"
            + "".join(f"{a} {x:4.2f}  " for a, x in zip(ARMS[:-1], iso, strict=True))
            + f"stopped: rule {stop[0]:.0%}, probe {stop[1]:.0%}, quick {stop[2]:.0%}"
        )
    return lines


def report(rows: list[dict[str, object]]) -> str:
    named = dict(conditions(rows))
    lines = ["Planned comparisons, all systems (mean ± 95% half-width, two-sided p, Holm)"]
    cells = [(c, a, b, *difference(named[c], a, b)) for c, a, b in PLANNED if c in named]
    for (c, a, b, m, h, p), q in zip(cells, holm([x[5] for x in cells]), strict=True):
        lines.append(f"  {c:16} {a} - {b:8}{m:+8.4f} ±{h:7.4f}  p={p:.3f} Holm {q:.3f}")
    lines += [""]
    lines += table(rows, "All systems")
    for family, title in (("eight", "The eight systems"), ("written", "The written systems")):
        part = [r for r in rows if r["family"] == family]
        if part:
            lines += ["", *table(part, title)]
    lines += ["", "The probe, at the first period with an isolation (probe arm), all systems"]
    for name, part in conditions(rows):
        probed = [r for r in part if v(r, "probe_isolations") > 0]
        if not probed:
            continue
        check = np.mean([v(r, "probe_probe_check") for r in probed])
        gain = np.mean([v(r, "probe_probe_gain") for r in probed])
        lines.append(
            f"  {name:16} worlds probed {len(probed) / len(part):4.0%}  self-check {check:+.4f}"
            f"  believed gain {gain:+.4f}"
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
