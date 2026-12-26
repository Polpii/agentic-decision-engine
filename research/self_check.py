"""Can a planner see its own optimism without a twin of the true world?

Reviews of the paper noted that the exact account of research/decomposition.py needs a twin of the
true world, which an operator does not have. This module checks a planner against what it can
observe: at every decision it forecasts, node by node, the loss of the next epoch under the plan it
executes, then compares the forecast with what the world shows.

The residual of a node mixes two errors. Errors that do not depend on the plan, such as a storm the
planner does not know, raise the residual of every node alike; they do not change which plan is best
and cancel in the optimism, the believed gain of a plan minus its true gain. Errors that the plan
triggers, such as overloads around an isolated node, raise the residual only where the plan acts.
The self-check is therefore a difference in residuals: the excess residual of the nodes whose
forecast the plan changes, against the residual per node of the others, which serve as a control.
It needs only the planner's own simulator and the readings of the world.

A planner may also act on it: :class:`Gated` stops isolating once the summed self-check exceeds a
threshold. The threshold and the reading of the forecast were chosen on development seeds.

The study validates the self-check against the twin's account on the worlds of the decomposition
study: no error, and each hidden cause missing from the planner or phantom in it. Arms: doing
nothing, the search (with the twin's account and the self-check), the gated search, and never
isolating. The study was not registered in advance. Its analyses are those of :func:`report`,
written before the evaluation seeds were run.

Usage:
    python research/self_check.py PART           PART is a key of SEEDS
    python research/self_check.py report PART    print the report of a finished part
"""

from __future__ import annotations

import csv
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, before numpy is loaded

import numpy as np
from decomposition import ERRORS, Decomposed, configuration
from decomposition import SYSTEMS as ALL_SYSTEMS
from direction import by_system, holm, interval, no_isolation, provenance, waiting
from scipy.stats import rankdata, spearmanr
from wrong_simulator import Believer, true_cause

from adie.core.dynamics import State, step
from adie.core.interventions import Action, PlanEffects
from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem
from adie.core.montecarlo import ENSEMBLE, PlanSimulator
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "self-check"
SEEDS = {"check": (93_300, 1), "development": (93_310, 6), "evaluation": (96_000, 20)}
SYSTEMS = tuple(s for s in ALL_SYSTEMS if s != "ieee14")  # as the decomposition study
SIMS = 256  # rollouts of the forecast at each decision
#: A node is touched by a plan when the plan changes its forecast loss by at least this share of
#: the largest change of any node.
TOUCHED = 0.1
#: Summed self-check above which the gated planner stops isolating, in units of mission loss.
THRESHOLD = 0.01


def forecast(
    sim: PlanSimulator, plans: Sequence[Sequence[Action]], steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean failure and service of each node over the next ``steps`` steps, ``(plan, node)``.

    The rollouts of :class:`PlanSimulator`, kept per node; same simulator, its own random numbers.
    """
    system, c, n = sim.system, len(plans), sim.system.n
    rng = np.random.default_rng([sim.seed, 7_919, steps])
    per = SIMS // ENSEMBLE
    start = rng.random((ENSEMBLE, 1, per, n), dtype=F32)
    uniforms = rng.random((steps, ENSEMBLE, 1, per, n), dtype=F32)
    sigma = F32(sim.parameter_sigma)
    normal = rng.standard_normal((ENSEMBLE, 1, n, n), dtype=F32)
    edges = system.edge_hazard * np.exp(sigma * normal - sigma**2 / 2)
    effects = PlanEffects(system, plans, sim.persistent, sim.epoch_len)
    failed = np.broadcast_to(start < sim.belief, (ENSEMBLE, c, per, n))
    state = State.initial(system, failed)
    lift = (None, slice(None), None, slice(None))
    mech = sim.mechanism
    strikes = None
    if mech:
        strikes = mech.strikes(rng.random((steps, ENSEMBLE, 1, per, mech.groups), dtype=F32))
    fail_sum, serve_sum = np.zeros((c, n)), np.zeros((c, n))
    for t in range(steps):
        now, extra = effects.at(t).reshape(lift), None
        if mech and strikes is not None:
            extra = mech.hazard(state.failed, now, strikes[t])
        state = step(
            system,
            state,
            now,
            uniforms[t],
            edge_hazard=edges,
            hazard_scale=sim.hazard_scale,
            edge_scale=sim.edge_scale,
            extra=extra,
        )
        if mech:
            share = mech.served(state.failed, now)
            if share is not None:
                state.service = (state.service * share).astype(F32)
        fail_sum += np.broadcast_to(state.failed, (ENSEMBLE, c, per, n)).mean(axis=(0, 2))
        serve_sum += np.broadcast_to(state.service, (ENSEMBLE, c, per, n)).mean(axis=(0, 2))
    return fail_sum / steps, serve_sum / steps


class Watched(Believer):
    """A believer that checks, at every decision, its forecast of the next epoch against the world.

    ``record`` holds sums over decisions, in units of mission loss (losses per step, weighted by
    the share of the mission that each epoch covers):

    - ``residual``: realized loss minus forecast loss, all nodes;
    - ``self_check``: residual of the touched nodes minus what they would have shown at the
      residual per node of the untouched ones;
    - ``believed_epoch_gain``: the forecast gain of the plan over doing nothing in the epoch.
    """

    threshold: float | None = None  # stop isolating above this summed self-check

    def __init__(
        self, config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
    ) -> None:
        super().__init__(config, truth, system, believed)
        self.record = {"residual": 0.0, "self_check": 0.0, "believed_epoch_gain": 0.0}
        self.record |= {"gated_at": -1.0}
        self._states: list[tuple[np.ndarray, np.ndarray]] | None = None

    def _sense(self, first: bool = False) -> None:
        super()._sense(first)
        if self._states is not None and not first:
            state = self.world.state
            self._states.append((state.failed.copy(), state.service.copy()))

    def execute(self, plan: list[Action]) -> None:
        ctx, cfg = self.context, self.config
        assert ctx is not None
        steps = min(cfg.epoch_len, cfg.steps - self.world.t)
        failed, served = forecast(ctx.simulator, [[], plan], steps)
        self._states = []
        super().execute(plan)
        seen = self._states
        self._states = None
        w, weight = cfg.weights, self.world.system.weight
        share = len(seen) / cfg.steps

        def loss(f: np.ndarray, s: np.ndarray) -> np.ndarray:
            return np.asarray(weight * (w.risk * f + w.service * (1 - s)) * share)

        hat = loss(failed, served)  # (2, node): nothing, plan
        real = loss(np.mean([f for f, _ in seen], 0), np.mean([s for _, s in seen], 0))
        residual = real - hat[1]
        change = np.abs(hat[0] - hat[1])
        touched = change >= TOUCHED * change.max() if change.max() > 0 else change > 1
        excess = 0.0
        if touched.any() and (~touched).any():
            control = residual[~touched].sum() / max(weight[~touched].sum(), 1e-12)  # per weight
            excess = float(residual[touched].sum() - weight[touched].sum() * control)
        self.record["residual"] += float(residual.sum())
        self.record["self_check"] += excess
        self.record["believed_epoch_gain"] += float((hat[0] - hat[1]).sum())
        if (
            self.threshold is not None
            and self.record["gated_at"] < 0
            and self.record["self_check"] > self.threshold
        ):
            self.record["gated_at"] = float(self.world.t)
            self.config = no_isolation(self.config)


class Gated(Watched):
    threshold = THRESHOLD


class WatchedDecomposed(Watched, Decomposed):
    """The self-check and the twin's account, on the same mission."""


def play(cls, config, truth, system, believed, strategy="greedy_mc"):  # type: ignore[no-untyped-def]
    m = cls(
        config.model_copy(update={"strategy": strategy, "auto_approve": True}),
        truth,
        system,
        believed,
    )
    m.start()
    out = {"loss": m.result.loss} | m.record
    if isinstance(m, Decomposed):
        out |= m.account
    return out


def arms(config, truth, system, believed, prefix=""):  # type: ignore[no-untyped-def]
    """The search with both accounts, the gated search and never isolating, flat."""
    naive = play(WatchedDecomposed, config, truth, system, believed)
    gated = play(Gated, config, truth, system, believed)
    never = play(Watched, no_isolation(config), truth, system, believed)
    row = {prefix + "naive": naive.pop("loss")} | {prefix + k: v for k, v in naive.items()}
    row |= {prefix + "gated": gated["loss"], prefix + "gated_at": gated["gated_at"]}
    return row | {prefix + "never": never["loss"]}


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    clean_wait = waiting(config, none, usual)
    base = {"system": system, "seed": seed}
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


def optimism(r: dict[str, object]) -> float:
    return v(r, "gain_planner") - v(r, "gain_world")


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve: chance that a positive scores above a negative."""
    pos, neg = label.sum(), (~label).sum()
    if not pos or not neg:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def validation(rows: list[dict[str, object]], name: str) -> list[str]:
    """How well each observable statistic tracks the twin's optimism and flags harm."""
    omega = np.array([optimism(r) for r in rows])
    harmful = np.array([-v(r, "gain_world") > 0 for r in rows])  # the twin finds a true loss
    lines = [f"Validation against the twin ({name}; worlds pooled, {len(rows)} worlds)"]
    lines.append(f"  worlds where the twin finds a true loss: {int(harmful.sum())}")
    for label, key in (
        ("self-check", "self_check"),
        ("residual, all nodes", "residual"),
        ("believed gain", "gain_planner"),
    ):
        x = np.array([v(r, key) for r in rows])
        rho = spearmanr(x, omega).statistic
        lines.append(
            f"  {label:20} Spearman with optimism {rho:+.2f}; AUC for a true loss "
            f"{auc(x, harmful):.2f}"
        )
    return lines


def conditions(rows: list[dict[str, object]]) -> list[tuple[str, list[dict[str, object]]]]:
    out = []
    for error, direction in [("none", "none")] + [
        (e, d) for e in ERRORS for d in ("missing", "phantom")
    ]:
        part = [r for r in rows if r["error"] == error and r["direction"] == direction]
        if part:
            out.append((f"{direction} {error}" if error != "none" else "no error", part))
    return out


def report(rows: list[dict[str, object]]) -> str:
    systems = sorted({str(r["system"]) for r in rows})
    lines = [
        f"{len(systems)} systems, {len(rows) // max(1, len(conditions(rows)))} worlds per "
        "condition; systems are the unit (mean ± 95% half-width, two-sided p)",
        "",
    ]
    lines += validation(rows, "all conditions")
    lines += [""]
    for name, part in conditions(rows):
        omega = np.array([optimism(r) for r in part])
        x = np.array([v(r, "self_check") for r in part])
        rho = spearmanr(x, omega).statistic
        m, h, _ = (
            interval(np.array(list(by_system(part, optimism).values()))) if part else (0, 0, 0)
        )
        s, sh, _ = interval(np.array(list(by_system(part, lambda r: v(r, "self_check")).values())))
        lines.append(
            f"  {name:16} optimism {m:+.4f} ±{h:.4f}  self-check {s:+.4f} ±{sh:.4f}  "
            f"Spearman {rho:+.2f}"
        )
    lines += ["", "Arms against the search (mission loss), Holm over the table"]
    cells, ps = [], []
    for name, part in conditions(rows):
        for label, a, b in (
            ("search - nothing", "naive", "waiting"),
            ("gated - search", "gated", "naive"),
            ("gated - never", "gated", "never"),
            ("gated - nothing", "gated", "waiting"),
        ):
            m, h, p = interval(
                np.array(list(by_system(part, lambda r, a=a, b=b: v(r, a) - v(r, b)).values()))
            )
            gated = float(np.mean([v(r, "gated_at") >= 0 for r in part]))
            cells.append((name, label, m, h, p, gated))
            ps.append(p)
    for (name, label, m, h, p, gated), q in zip(cells, holm(ps), strict=True):
        lines.append(
            f"  {name:16} {label:17}{m:+8.4f} ±{h:7.4f}  p={p:.3f} Holm {q:.3f}"
            f"  gate closed in {gated:.0%}"
        )
    return "\n".join(lines)


def read(part: str) -> list[dict[str, object]]:
    with (OUT / f"{part}.csv").open(encoding="utf-8") as f:
        return [
            {k: (v if k in ("system", "error", "direction") else float(v)) for k, v in r.items()}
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
