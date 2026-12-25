"""Is it errors about actions that hurt, or errors that flatter acting?

Each hidden cause is tested in two directions: missing (the world has it, the planner's simulator
does not) and phantom (the simulator has it, the world does not). At every decision the chosen plan
and doing nothing are also valued under both simulators, which measures the error term of the
bound in the paper. The plan and the marks are in docs/direction.md.

Usage:
    python research/direction.py PART           PART is a key of SEEDS
    python research/direction.py report PART    print the report of a finished part
"""

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from generality import SYSTEMS as BASE_SYSTEMS
from generality import configuration as base_configuration
from meaningful import bank, to_graph
from scipy.stats import spearmanr
from scipy.stats import t as student
from wrong_simulator import Believer, true_cause

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.core.rng import stream
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "direction"
SEEDS = {
    "check": (76_900, 1),
    "development": (76_000, 2),
    "judgement": (86_000, 20),
    "reobserve-check": (78_900, 1),
    "reobserve": (88_000, 20),
}
UNCERTAINTY = 0.4
ERRORS = ("storm", "remote", "rebound")
LEVELS = (1, 2, 3)
AUDIT_SIMS = 192  # rollouts per plan for the audit of each decision
BANK = {s["key"]: s for s in bank()}
SYSTEMS = (*BASE_SYSTEMS, *BANK)
#: The direction in which an error flatters acting, where it is clear before any run. A missing
#: rebound hides a harm of isolation; phantom links make isolation, which cuts them, look better.
#: Storm is left out: hardening lowers its hazard, but a storm also adds failures that no action
#: prevents, so the sign of its error on the chosen plan is not clear in advance.
OPTIMISTIC = {"remote": "phantom", "rebound": "missing"}


def configuration(system: str, seed: int, epoch_len: int = 6) -> MissionConfig:
    if system in BASE_SYSTEMS:
        config = base_configuration(system, UNCERTAINTY, seed)
    else:
        graph = to_graph(BANK[system])
        rng = stream(seed, "start", system)
        count = max(2, round(len(graph.nodes) / 15))
        start = [graph.nodes[int(k)].id for k in rng.choice(len(graph.nodes), count, replace=False)]
        config = MissionConfig(
            graph=graph, initial_failures=start, uncertainty=UNCERTAINTY, seed=seed
        )
    return config.model_copy(update={"epoch_len": epoch_len})


class Audited(Believer):
    """A believer that also values its chosen plan and doing nothing under the true cause."""

    def __init__(
        self, config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
    ) -> None:
        super().__init__(config, truth, system, believed)
        self.truth = truth
        self.audit = {"believed_gain": 0.0, "true_gain": 0.0, "size": 0.0, "isolations": 0.0}

    def execute(self, plan: list[Action]) -> None:
        ctx = self.context
        assert ctx is not None
        if plan:
            twin = copy.copy(ctx.simulator)
            twin._cache, twin._noise = {}, {}
            twin.mechanism = self.truth
            hat = ctx.simulator.evaluate([[], plan], AUDIT_SIMS, channel="audit")
            true = twin.evaluate([[], plan], AUDIT_SIMS, channel="audit")
            self.audit["believed_gain"] += hat[0].objective - hat[1].objective
            self.audit["true_gain"] += true[0].objective - true[1].objective
            self.audit["size"] += sum(
                abs(h.objective - j.objective) for h, j in zip(hat, true, strict=True)
            ) / len(hat)
            self.audit["isolations"] += sum(a.type is ActionType.ISOLATE for a in plan)
        super().execute(plan)


def audited(
    config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
) -> dict[str, float]:
    m = Audited(
        config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}),
        truth,
        system,
        believed,
    )
    m.start()
    out = {"loss": m.result.loss} | m.audit
    out["optimism"] = out["believed_gain"] - out["true_gain"]  # b(nothing) - b(chosen), summed
    return out


def waiting(config: MissionConfig, truth: Mechanism, system: CompiledSystem) -> float:
    m = Believer(
        config.model_copy(update={"strategy": "noop", "auto_approve": True}),
        truth,
        system,
        Mechanism.none(system.n),
    )
    m.start()
    return m.result.loss


def no_isolation(config: MissionConfig) -> MissionConfig:
    limits = config.constraints.model_copy(update={"max_isolations": 0})
    return config.model_copy(update={"constraints": limits})


def row(base: dict[str, object], wait: float, naive: dict[str, float], ref: dict[str, float]):  # type: ignore[no-untyped-def]
    return base | {
        "waiting": wait,
        "naive": naive["loss"],
        "reference": ref["loss"],
        "optimism": naive["optimism"],
        "size": naive["size"],
        "believed_gain": naive["believed_gain"],
        "true_gain": naive["true_gain"],
        "naive_isolations": naive["isolations"],
        "reference_isolations": ref["isolations"],
    }


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    """One world: every error, level and direction, with greedy Monte Carlo."""
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    clean_wait = waiting(config, none, usual)
    clean = audited(config, none, usual, none)
    base = {"system": system, "seed": seed, "nodes": compiled.n}
    rows = [
        row(base | {"error": "none", "level": 0, "direction": "none"}, clean_wait, clean, clean)
        | {"no_isolation": audited(no_isolation(config), none, usual, none)["loss"]}
    ]
    for error in ERRORS:
        for level in LEVELS:
            cause = true_cause(error, level, compiled, seed)
            tag = base | {"error": error, "level": level}
            missing = row(
                tag | {"direction": "missing"},
                waiting(config, cause, usual),
                audited(config, cause, usual, none),
                audited(config, cause, usual, cause),
            )
            if error == "rebound" and level == 3:
                missing["no_isolation"] = audited(no_isolation(config), cause, usual, none)["loss"]
            phantom = row(
                tag | {"direction": "phantom"},
                clean_wait,
                audited(config, none, usual, cause),
                clean,
            )
            rows += [missing, phantom]
    return rows


def run_reobserve(job: tuple[str, int]) -> list[dict[str, object]]:
    """Missing causes at full strength, with a decision every 6 steps or once at the start."""
    system, seed = job
    rows = []
    for epoch_len in (6, 24):
        config = configuration(system, seed, epoch_len)
        start = Mission(config)
        compiled, usual = start.world.system, start.estimate
        none = Mechanism.none(compiled.n)
        for error in ERRORS:
            cause = true_cause(error, 3, compiled, seed)
            rows.append(
                row(
                    {
                        "system": system,
                        "seed": seed,
                        "epoch_len": epoch_len,
                        "error": error,
                        "level": 3,
                        "direction": "missing",
                    },
                    waiting(config, cause, usual),
                    audited(config, cause, usual, none),
                    audited(config, cause, usual, cause),
                )
            )
    return rows


# --- analysis --------------------------------------------------------------------------------


def interval(x: np.ndarray) -> tuple[float, float, float]:
    """Mean, half-width of the 95% t interval, and two-sided p against zero."""
    mean, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    half = float(student.ppf(0.975, len(x) - 1) * se)
    p = float(2 * student.sf(abs(mean) / max(se, 1e-12), len(x) - 1))
    return mean, half, p


def by_system(rows: list[dict[str, object]], value) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """The mean of ``value`` over the worlds of each system: systems are the unit."""
    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(str(r["system"]), []).append(float(value(r)))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def harm(r: dict[str, object]) -> float:
    return float(r["naive"]) - float(r["waiting"])  # type: ignore[arg-type]


def regret(r: dict[str, object]) -> float:
    return float(r["naive"]) - float(r["reference"])  # type: ignore[arg-type]


def cell(rows, error, level, direction):  # type: ignore[no-untyped-def]
    return [
        r
        for r in rows
        if r["error"] == error and int(r["level"]) == level and r["direction"] == direction
    ]


def holm(ps: list[float]) -> list[float]:
    order, out, worst = np.argsort(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - k)))
        out[i] = worst
    return out


def report(rows: list[dict[str, object]]) -> str:
    systems = sorted({str(r["system"]) for r in rows})
    lines = [
        f"{len(systems)} systems, {len({(r['system'], r['seed']) for r in rows})} worlds",
        "",
        "Per cell, systems as the unit (mean ± 95% half-width over systems)",
        f"{'cell':22}{'harm':>18}{'regret':>18}{'optimism':>10}{'size':>8}{'isol.':>7}",
    ]
    for error in ERRORS:
        for direction in ("missing", "phantom"):
            for level in LEVELS:
                part = cell(rows, error, level, direction)
                if not part:
                    continue
                h = interval(np.array(list(by_system(part, harm).values())))
                g = interval(np.array(list(by_system(part, regret).values())))
                o = np.mean(list(by_system(part, lambda r: r["optimism"]).values()))
                s = np.mean(list(by_system(part, lambda r: r["size"]).values()))
                i = np.mean(list(by_system(part, lambda r: r["naive_isolations"]).values()))
                lines.append(
                    f"{error} {direction} {level}".ljust(22)
                    + f"{h[0]:+9.4f} ±{h[1]:7.4f}{g[0]:+9.4f} ±{g[1]:7.4f}"
                    + f"{o:+10.4f}{s:8.4f}{i:7.2f}"
                )
    clean = [r for r in rows if r["error"] == "none"]
    if clean:
        v = interval(
            np.array(
                list(
                    by_system(
                        clean,
                        lambda r: (
                            float(r["reference"])  # type: ignore[arg-type]
                            - float(r["waiting"])
                        ),
                    ).values()
                )
            )
        )  # type: ignore[arg-type]
        lines.append(f"no error, planning minus waiting: {v[0]:+.4f} ± {v[1]:.4f}")

    lines += [
        "",
        "Mark 1: no meaningful harm where the error is pessimistic about acting (level 3)",
    ]
    met1 = 0
    for error in OPTIMISTIC:
        direction = "missing" if OPTIMISTIC[error] == "phantom" else "phantom"
        h = interval(np.array(list(by_system(cell(rows, error, 3, direction), harm).values())))
        ok = h[0] + h[1] < 0.010
        met1 += ok
        lines.append(
            f"  {error} {direction}: harm {h[0]:+.4f} ± {h[1]:.4f}  {'yes' if ok else 'no'}"
        )
    lines.append(f"  MARK 1 {'MET' if met1 == 2 else 'NOT MET'} ({met1} of 2)")

    lines += [
        "",
        "Mark 2: regret is larger in the optimistic direction, paired over systems (level 3)",
    ]
    tests = []
    for error in OPTIMISTIC:
        opt = by_system(cell(rows, error, 3, OPTIMISTIC[error]), regret)
        other = "missing" if OPTIMISTIC[error] == "phantom" else "phantom"
        pes = by_system(cell(rows, error, 3, other), regret)
        d = np.array([opt[k] - pes[k] for k in opt if k in pes])
        tests.append((error, *interval(d)))
    adjusted = holm([t[3] for t in tests])
    met2 = 0
    for (error, mean, half, _p), p in zip(tests, adjusted, strict=True):
        ok = mean > 0 and p < 0.05
        met2 += ok
        lines.append(
            f"  {error}: {mean:+.4f} ± {half:.4f}  Holm p={p:.4f}  {'yes' if ok else 'no'}"
        )
    lines.append(f"  MARK 2 {'MET' if met2 == 2 else 'NOT MET'} ({met2} of 2)")
    lines.append("  descriptive, added after the check: harm(optimistic) - harm(pessimistic)")
    for error in ERRORS:
        directions = ("phantom", "missing") if error != "rebound" else ("missing", "phantom")
        first, second = (by_system(cell(rows, error, 3, d), harm) for d in directions)
        d = interval(np.array([first[k] - second[k] for k in first if k in second]))
        lines.append(f"    {error} {directions[0]} minus {directions[1]}: {d[0]:+.4f} ± {d[1]:.4f}")

    lines += ["", "Mark 3: measured optimism predicts harm better than error size (system cells)"]
    cells = [(e, k, d) for e in ERRORS for k in LEVELS for d in ("missing", "phantom")]
    table = []  # one entry per system and cell: harm, optimism, size
    for e, k, d in cells:
        part = cell(rows, e, k, d)
        hs, os_, ss = (
            by_system(part, f) for f in (harm, lambda r: r["optimism"], lambda r: r["size"])
        )
        table += [(s, hs[s], os_[s], ss[s]) for s in hs]
    if table:

        def rhos(entries):  # type: ignore[no-untyped-def]
            a = np.array([x[1:] for x in entries])
            return spearmanr(a[:, 0], a[:, 1])[0], spearmanr(a[:, 0], a[:, 2])[0]

        r_opt, r_size = rhos(table)
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            pick = rng.choice(systems, len(systems))
            sample = [x for s in pick for x in table if x[0] == s]
            a, b = rhos(sample)
            diffs.append(a - b)
        low, high = np.percentile(diffs, [2.5, 97.5])
        ok = r_opt > 0 and low > 0
        lines.append(
            f"  rho(harm, optimism) {r_opt:+.3f}, rho(harm, size) {r_size:+.3f}, "
            f"difference 95% [{low:+.3f}, {high:+.3f}]  MARK 3 {'MET' if ok else 'NOT MET'}"
        )

    reb = cell(rows, "rebound", 3, "missing")
    if reb:
        h = interval(np.array(list(by_system(reb, harm).values())))
        lines += [
            "",
            f"Mark 4: missing rebound 3, harm over {len(systems)} systems: "
            f"{h[0]:+.4f} ± {h[1]:.4f}  MARK 4 {'MET' if h[0] - h[1] > 0 else 'NOT MET'}",
        ]
        iso = by_system(reb, lambda r: r["naive_isolations"])
        hh = by_system(reb, harm)
        rho = spearmanr([iso[s] for s in hh], [hh[s] for s in hh])[0]
        lines.append(f"  descriptive: rho(harm, isolations per mission) over systems {rho:+.3f}")
        if "no_isolation" in reb[0]:
            ni = interval(
                np.array(
                    list(
                        by_system(
                            reb, lambda r: float(r["no_isolation"]) - float(r["reference"])
                        ).values()
                    )
                )
            )  # type: ignore[arg-type]
            lines.append(
                f"  descriptive: never isolating, minus informed: {ni[0]:+.4f} ± {ni[1]:.4f}"
            )
            nc = interval(
                np.array(
                    list(
                        by_system(
                            clean, lambda r: float(r["no_isolation"]) - float(r["reference"])
                        ).values()
                    )
                )
            )  # type: ignore[arg-type]
            lines.append(
                f"  descriptive: never isolating, no error, minus planning: "
                f"{nc[0]:+.4f} ± {nc[1]:.4f}"
            )
    return "\n".join(lines)


def report_reobserve(rows: list[dict[str, object]]) -> str:
    lines = ["Regret against informed, systems as the unit, by decision interval"]
    for error in ERRORS:
        parts = {
            e: by_system(
                [r for r in rows if r["error"] == error and int(r["epoch_len"]) == e], regret
            )
            for e in (6, 24)
        }
        six, once = (interval(np.array(list(parts[e].values()))) for e in (6, 24))
        diff = interval(np.array([parts[24][s] - parts[6][s] for s in parts[6]]))
        lines.append(
            f"  {error}: every 6 steps {six[0]:+.4f} ± {six[1]:.4f}; once {once[0]:+.4f} ± "
            f"{once[1]:.4f}; once minus every 6 {diff[0]:+.4f} ± {diff[1]:.4f}"
        )
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {
                k: (v if k in ("system", "error", "direction") else float(v or "nan"))
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def provenance(part: str, first: int, count: int, out: Path = OUT) -> None:
    """Write which seeds and which commit produced a part, and whether the code had changed."""
    git, here = shutil.which("git") or "git", Path(__file__).parent
    # Fixed arguments, no outside input.
    commit = subprocess.run([git, "rev-parse", "HEAD"], capture_output=True, text=True, cwd=here)  # noqa: S603
    changed = subprocess.run(  # noqa: S603
        [git, "status", "--porcelain", "--", ":/research", ":/src"],
        capture_output=True,
        text=True,
        cwd=here,
    )
    record = {
        "part": part,
        "seeds": [first, first + count - 1],
        "commit": commit.stdout.strip(),
        "uncommitted_changes": bool(changed.stdout.strip()),
    }
    (out / f"{part}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def main(part: str) -> None:
    first, count = SEEDS[part]
    systems = BASE_SYSTEMS if part.startswith("reobserve") else SYSTEMS
    jobs = [(s, first + i) for i in range(count) for s in systems]
    work = run_reobserve if part.startswith("reobserve") else run
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 5 // 8)) as pool:
        rows = [r for batch in pool.map(work, jobs, chunksize=1) for r in batch]
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / f"{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance(part, first, count)
    print((report_reobserve if part.startswith("reobserve") else report)(read(part)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        name = sys.argv[2] if len(sys.argv) > 2 else "judgement"
        print((report_reobserve if name.startswith("reobserve") else report)(read(name)))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "check")
