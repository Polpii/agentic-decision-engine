"""What is the harm made of, and how much could an executed trajectory reveal about a fear?

Two questions a review asked about the blind-caution study (research/blind_caution.py), answered on
the same worlds (same systems, same seeds), so every loss here must equal the one recorded there:

1. Parts of the harm. The mission loss adds failures, lost service and spending. Each arm's three
   parts are recorded, with the number of actions of each type.

2. The coupling bound. Proposition 3 bounds how differently two worlds can look along the executed
   trajectory by the expected sum of ``Delta_t``, the difference in hazard of the working
   components. For the planner that fears links that do not exist, the other world is the one where
   they do. ``exposure`` measures ``Delta_t`` along the trajectories really executed:

    all      every phantom link, over the mission
    cut      in each period, only the links that touch a component isolated in that period
    touched  the links that touch a component isolated at any time of the mission, over the mission

   For a missing rebound the other world is the one without it (``all`` only).

The other world is also run ("known remote"): the links exist and the planner believes in them. The
planner and its simulator are those of the phantom remote; only the world differs. Comparing how
often the probe stops in the two is the comparison of Corollary 1, over a whole mission.

Not registered in advance, and written after the results of the blind-caution study were known.

Usage:
    python research/harm_parts.py PART           PART is a key of SEEDS
    python research/harm_parts.py report PART    print the report of a finished part
"""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from blind_caution import Guarded, Penalized
from blind_caution import read as read_blind
from cautious import SYSTEMS, Cautious, Probe, Start, configuration
from decomposition import ERRORS
from direction import BANK, by_system, interval, no_isolation, provenance
from wrong_simulator import Believer, true_cause

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "harm-parts"
SEEDS = {"check": (98_300, 1), "evaluation": (98_000, 20)}
ARMS = ("search", "start", "probe", "penalty2", "penalty3", "never")
PARTS = ("failures", "service", "spending")
KINDS = ("isolate", "harden", "restore", "backup", "inspect")
EXPOSURES = ("all", "touched", "cut", "cut_periods")
CONDITIONS = ("no error", *(f"{d} {e}" for e in ERRORS for d in ("missing", "phantom")))
CONDITIONS = (*CONDITIONS, "known remote")


class Exposure:
    """Accumulates the hazard by which ``rival`` differs from the world, along one mission."""

    def __init__(self, mission: Mission, rival: Mechanism) -> None:
        self.world, self.rival = mission.world, rival
        n = self.world.system.n
        self.links = np.zeros((n, n))  # hazard of each rival link in the current period
        self.total = 0.0
        self.periods: list[tuple[np.ndarray, np.ndarray]] = []  # links' hazard, isolated
        inner = self.world.advance

        def advance():  # type: ignore[no-untyped-def]
            self.step()
            return inner()

        self.world.advance = advance  # type: ignore[method-assign]

    def step(self) -> None:
        world, system = self.world, self.world.system
        effects, failed = world.current_effects(), world.state.failed
        scale = system.vulnerability * effects.hazard * (failed == 0)  # only working ones can fail
        if system.load_coupling:
            scale = scale * (1 + system.load_coupling * (failed @ system.peers))
        still = np.zeros(self.rival.groups, np.float32)
        theirs = self.rival.hazard(failed, effects, still)
        truth = world.mechanism
        ours = truth.hazard(failed, effects, np.zeros(truth.groups, np.float32)) if truth else 0.0
        self.total += float((np.abs(theirs - ours) * scale).sum())
        flow = effects.flow
        self.links += (failed * flow)[:, None] * self.rival.links * (flow * scale)[None, :]

    def close(self, isolated: np.ndarray) -> None:
        """End a decision period in which ``isolated`` components were isolated."""
        self.periods.append((self.links, isolated))
        self.links = np.zeros_like(self.links)

    @staticmethod
    def touching(isolated: np.ndarray) -> np.ndarray:
        return isolated[:, None] | isolated[None, :]

    def summary(self) -> dict[str, float]:
        ever = np.any([i for _, i in self.periods], axis=0)
        cut = [float(m[self.touching(i)].sum()) for m, i in self.periods if i.any()]
        return {
            "all": self.total,
            "touched": float(sum(m[self.touching(ever)].sum() for m, _ in self.periods)),
            "cut": float(sum(cut)),
            "cut_periods": float(len(cut)),
        }


def parts(m: Mission) -> dict[str, float]:
    assert m.result is not None
    w, r = m.config.weights, m.result
    return {
        "failures": w.risk * r.failed_share,
        "service": w.service * (1 - r.availability),
        "spending": w.cost * r.spent / m.config.constraints.total_budget,
    }


def play(m: Cautious, rival: Mechanism | None) -> dict[str, float]:
    exposure = Exposure(m, rival) if rival is not None else None
    counts = dict.fromkeys(KINDS, 0)
    execute = m.execute

    def counted(plan: list[Action]) -> None:
        isolated = np.zeros(m.world.system.n, bool)
        for a in plan:
            counts[a.type.value] += 1
            if a.type is ActionType.ISOLATE:
                isolated[m.world.system.index[a.target]] = True
        execute(plan)
        if exposure:
            exposure.close(isolated)

    m.execute = counted  # type: ignore[method-assign]
    m.start()
    assert m.result is not None
    out = {"loss": m.result.loss, "stopped_at": m.record["stopped_at"]} | parts(m)
    out |= {f"n_{k}": float(c) for k, c in counts.items()}
    seen = exposure.summary() if exposure else dict.fromkeys(EXPOSURES, float("nan"))
    return out | {f"d_{k}": x for k, x in seen.items()}


def nothing(config: MissionConfig, truth: Mechanism, system: CompiledSystem) -> dict[str, float]:
    cfg = config.model_copy(update={"strategy": "noop", "auto_approve": True})
    m = Believer(cfg, truth, system, Mechanism.none(system.n))
    m.start()
    assert m.result is not None
    return {"waiting_loss": m.result.loss} | {f"waiting_{k}": x for k, x in parts(m).items()}


def arms(
    config: MissionConfig,
    truth: Mechanism,
    system: CompiledSystem,
    believed: Mechanism,
    rival: Mechanism | None,
) -> dict[str, float]:
    cfg = config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True})
    made = {
        "search": Cautious(cfg, truth, system, believed),
        "start": Start(cfg, truth, system, believed),
        "probe": Probe(cfg, truth, system, believed),
        "penalty2": Guarded(cfg, truth, system, believed, Penalized(0.005)),
        "penalty3": Guarded(cfg, truth, system, believed, Penalized(0.01)),
        "never": Cautious(no_isolation(cfg), truth, system, believed),
    }
    return {f"{a}_{k}": x for a, m in made.items() for k, x in play(m, rival).items()}


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    """One world under every condition, all errors at full strength."""
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    base = {"system": system, "family": "written" if system in BANK else "eight", "seed": seed}
    cause = {e: true_cause(e, 3, compiled, seed) for e in ERRORS}
    clean = nothing(config, none, usual)
    cases = [("no error", none, none, None)]
    for e in ERRORS:
        # The bound is measured where the strikes of a storm play no part.
        cases.append((f"missing {e}", cause[e], none, None if e == "storm" else none))
        cases.append((f"phantom {e}", none, cause[e], None if e == "storm" else cause[e]))
    cases.append(("known remote", cause["remote"], cause["remote"], none))
    return [
        base
        | {"condition": name}
        | (clean if truth is none else nothing(config, truth, usual))
        | arms(config, truth, usual, believed, rival)
        for name, truth, believed, rival in cases
    ]


# --- analysis --------------------------------------------------------------------------------


def v(r: dict[str, object], key: str) -> float:
    return float(r[key])  # type: ignore[arg-type]


def gap(rows: list[dict[str, object]], a: str, b: str) -> tuple[float, float, float]:
    return interval(np.array(list(by_system(rows, lambda r: v(r, a) - v(r, b)).values())))


def mean(rows: list[dict[str, object]], key: str) -> float:
    return float(np.mean(list(by_system(rows, lambda r: v(r, key)).values())))


def reproduction(rows: list[dict[str, object]], part: str) -> str:
    """The largest difference from the losses of the blind-caution study on the same worlds."""
    old = {}
    for r in read_blind(part):
        name = "no error" if r["error"] == "none" else f"{r['direction']} {r['error']}"
        old[r["system"], int(v(r, "seed")), name] = r
    gaps = [
        abs(v(r, f"{a}_loss") - v(old[key], a))
        for r in rows
        if (key := (r["system"], int(v(r, "seed")), r["condition"])) in old
        for a in ("waiting", *ARMS)
    ]
    return f"Losses against blind-caution: {len(gaps)} compared, largest gap {max(gaps):.6f}"


def report(rows: list[dict[str, object]], part: str) -> str:
    lines = [reproduction(rows, part)]
    for family, title in (("eight", "The eight systems"), ("written", "The written systems")):
        mine = [r for r in rows if r["family"] == family]
        named = {c: [r for r in mine if r["condition"] == c] for c in CONDITIONS}
        lines += ["", f"{title}: arm minus doing nothing, and its three parts"]
        for c in CONDITIONS:
            lines.append(f"  {c}")
            for a in ARMS:
                m, h, p = gap(named[c], f"{a}_loss", "waiting_loss")
                cells = [gap(named[c], f"{a}_{k}", f"waiting_{k}")[:2] for k in PARTS]
                kinds = " ".join(f"{k[:3]} {mean(named[c], f'{a}_n_{k}'):.2f}" for k in KINDS)
                lines.append(
                    f"    {a:9}{m:+.4f} ±{h:.4f} p={p:.3f} |"
                    + "".join(
                        f" {k} {x:+.4f} ±{y:.4f}" for k, (x, y) in zip(PARTS, cells, strict=True)
                    )
                    + f" | {kinds}"
                )
        lines += [
            "",
            f"{title}: the coupling bound along the executed trajectories (search, start)",
        ]
        for c in ("phantom remote", "known remote", "missing rebound"):
            for a in ("search", "start"):
                acting = [r for r in named[c] if v(r, f"{a}_d_cut_periods") > 0]
                per = [v(r, f"{a}_d_cut") / v(r, f"{a}_d_cut_periods") for r in acting]
                lines.append(
                    f"  {c:16}{a:8} all links {mean(named[c], f'{a}_d_all'):.3f}"
                    f"  links of isolated ones, mission {mean(named[c], f'{a}_d_touched'):.3f}"
                    f"  while cut, per period {np.mean(per) if per else float('nan'):.4f}"
                    f"  (worlds isolating {len(acting)}/{len(named[c])})"
                )
        lines += ["", f"{title}: share of worlds where the probe stopped before the last period"]
        for c in CONDITIONS:
            share = np.mean([0 <= v(r, "probe_stopped_at") < 24 for r in named[c]])
            lines.append(f"  {c:16}{share:.3f}")
        rate = {
            c: by_system(named[c], lambda r: float(0 <= v(r, "probe_stopped_at") < 24))
            for c in CONDITIONS
        }
        for a, b in (("phantom remote", "known remote"), ("missing rebound", "no error")):
            m, h, p = interval(np.array([rate[a][s] - rate[b][s] for s in rate[a]]))
            lines.append(f"  {a} minus {b}: {m:+.3f} ±{h:.3f} p={p:.3f}")
        lines += [
            "",
            f"{title}: what caution costs where the feared links exist (arm minus search)",
        ]
        for a in ARMS[1:]:
            m, h, p = gap(named["known remote"], f"{a}_loss", "search_loss")
            lines.append(f"  {a:9}{m:+.4f} ±{h:.4f} p={p:.3f}")
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    text = ("system", "family", "condition")
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (x if k in text else float(x)) for k, x in r.items()} for r in csv.DictReader(f)
        ]


def main(part: str) -> None:
    first, count = SEEDS[part]
    jobs = [(s, first + i) for i in range(count) for s in SYSTEMS]
    workers = int(os.environ.get("ADIE_WORKERS", max(1, (os.cpu_count() or 2) // 4)))
    OUT.mkdir(parents=True, exist_ok=True)
    # Each finished world is written at once, so a run cut short resumes where it stopped.
    partial = OUT / f"{part}.partial.jsonl"
    done: dict[int, list[dict[str, object]]] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:  # a line cut off when the machine stopped
                continue
            done[entry["job"]] = entry["rows"]
    todo = [i for i in range(len(jobs)) if i not in done]
    print(f"{len(done)} of {len(jobs)} worlds already done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(workers) as pool, partial.open("a", encoding="utf-8") as log:
        futures = {pool.submit(run, jobs[i]): i for i in todo}
        for future in as_completed(futures):
            i = futures[future]
            done[i] = future.result()
            log.write(json.dumps({"job": i, "rows": done[i]}) + "\n")
            log.flush()
    rows = [r for i in range(len(jobs)) for r in done[i]]
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance(part, first, count, OUT)
    partial.unlink()
    text = report(read(part), part)
    (OUT / f"{part}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        print(report(read(sys.argv[2]), sys.argv[2]))
    else:
        main(sys.argv[1])
