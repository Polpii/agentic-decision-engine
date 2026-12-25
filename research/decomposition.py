"""Where does the harm of planning come from? An exact account against a twin of the true world.

Reviews of the paper noted that the audit of the earlier studies swaps only the hidden mechanism
into the planner's simulator: it keeps the planner's belief about which nodes have failed and its
noisy map. It is then not the error term of the bound, and is zero by construction when there is no
hidden mechanism, although planning does worse than doing nothing in about a third of those worlds.

This study values, at every executed decision, "the chosen plan now, then nothing" against
"nothing" under four simulators that differ one part at a time:

    planner   the planner's own simulator: its map, its belief, its mechanism
    cause     the same, with the true mechanism (the audit of the earlier studies)
    map       also the true map and parameters, without parameter noise
    world     also the true state of every node: a twin of the true world

By the performance-difference lemma, the sum over decisions of the twin's difference, "plan then
nothing" minus "nothing", equals in expectation the mission loss of planning minus that of doing
nothing. The study checks that account, then splits the optimism of the planner (its believed gain
minus the twin's) into the parts due to the mechanism, the map and the state. Values use the mean
loss, the quantity of the lemma; the planner itself ranks plans by mean and tail as before.

The study was not registered in advance. Its analyses are those of :func:`report`, written before
the evaluation seeds were run.

Usage:
    python research/decomposition.py PART           PART is a key of SEEDS
    python research/decomposition.py report PART    print the report of a finished part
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
from direction import AUDIT_SIMS, UNCERTAINTY, by_system, interval, provenance, waiting
from generality import configuration as grid_configuration
from wrong_simulator import Believer, true_cause

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import CompiledSystem
from adie.core.montecarlo import PlanSimulator
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import Mission, MissionConfig

OUT = Path(__file__).parents[1] / "results" / "decomposition"
SEEDS = {"check": (92_300, 1), "development": (92_310, 10), "evaluation": (95_000, 20)}
SYSTEMS = (*ENVIRONMENTS, "ieee24", "ieee30", "ieee39", "ieee57", "rts73")
#: The hidden causes at full strength, each missing from the planner or phantom in it.
ERRORS = ("storm", "remote", "rebound")  # storm needs 15 nodes, so no ieee14
STAGES = ("planner", "cause", "map", "world")


class Decomposed(Believer):
    """A believer that values each executed plan under the four simulators of the module."""

    def __init__(
        self, config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
    ) -> None:
        super().__init__(config, truth, system, believed)
        self.truth = truth
        self.account = {f"gain_{s}": 0.0 for s in STAGES} | {"objective_gain": 0.0}
        self.account |= {"isolations": 0.0, "decisions_acting": 0.0}

    def simulators(self) -> dict[str, PlanSimulator]:
        ctx, world, cfg = self.context, self.world, self.config
        assert ctx is not None
        own = ctx.simulator
        cause = copy.copy(own)
        cause._cache, cause._noise = {}, {}
        cause.mechanism = self.truth

        def twin(belief: np.ndarray) -> PlanSimulator:
            return PlanSimulator(
                world.system,
                belief,
                own.persistent,
                horizon=own.horizon,
                outcome_share=own.outcome_share,
                epoch_len=own.epoch_len,
                total_budget=own.total_budget,
                weights=cfg.weights,
                parameter_sigma=0.0,
                seed=own.seed,
                hazard_scale=world.hazard_scale,
                edge_scale=world.edge_scale,
                mechanism=self.truth,
            )

        return {
            "planner": own,
            "cause": cause,
            "map": twin(own.belief),
            "world": twin(world.state.failed),
        }

    def execute(self, plan: list[Action]) -> None:
        if plan:
            for stage, sim in self.simulators().items():
                nothing, chosen = sim.evaluate([[], plan], AUDIT_SIMS, channel="audit")
                self.account[f"gain_{stage}"] += nothing.loss_mean - chosen.loss_mean
                if stage == "planner":
                    self.account["objective_gain"] += nothing.objective - chosen.objective
            self.account["isolations"] += sum(a.type is ActionType.ISOLATE for a in plan)
            self.account["decisions_acting"] += 1
        super().execute(plan)


def decomposed(
    config: MissionConfig, truth: Mechanism, system: CompiledSystem, believed: Mechanism
) -> dict[str, float]:
    m = Decomposed(
        config.model_copy(update={"strategy": "greedy_mc", "auto_approve": True}),
        truth,
        system,
        believed,
    )
    m.start()
    return {"loss": m.result.loss} | m.account


def configuration(system: str, seed: int) -> MissionConfig:
    if system in ENVIRONMENTS:
        return MissionConfig(environment=system, uncertainty=UNCERTAINTY, seed=seed)
    return grid_configuration(system, UNCERTAINTY, seed)


def run(job: tuple[str, int]) -> list[dict[str, object]]:
    """One world: no error, then each cause missing and phantom, all at full strength."""
    system, seed = job
    config = configuration(system, seed)
    start = Mission(config)
    compiled, usual = start.world.system, start.estimate
    none = Mechanism.none(compiled.n)
    clean_wait = waiting(config, none, usual)
    base = {"system": system, "seed": seed, "nodes": compiled.n}
    rows = [
        base
        | {"error": "none", "direction": "none", "waiting": clean_wait}
        | decomposed(config, none, usual, none)
    ]
    for error in ERRORS:
        cause = true_cause(error, 3, compiled, seed)
        rows.append(
            base
            | {"error": error, "direction": "missing", "waiting": waiting(config, cause, usual)}
            | decomposed(config, cause, usual, none)
        )
        rows.append(
            base
            | {"error": error, "direction": "phantom", "waiting": clean_wait}
            | decomposed(config, none, usual, cause)
        )
    return rows


# --- analysis --------------------------------------------------------------------------------


def value(r: dict[str, object], key: str) -> float:
    return float(r[key])  # type: ignore[arg-type]


MEASURES = {
    "harm": lambda r: value(r, "loss") - value(r, "waiting"),
    "twin harm": lambda r: -value(r, "gain_world"),
    "residual": lambda r: value(r, "loss") - value(r, "waiting") + value(r, "gain_world"),
    "believed gain": lambda r: value(r, "gain_planner"),
    "optimism": lambda r: value(r, "gain_planner") - value(r, "gain_world"),
    "  of it, cause": lambda r: value(r, "gain_planner") - value(r, "gain_cause"),
    "  of it, map": lambda r: value(r, "gain_cause") - value(r, "gain_map"),
    "  of it, state": lambda r: value(r, "gain_map") - value(r, "gain_world"),
}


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
        "condition; systems are the unit (mean ± 95% half-width over systems, two-sided p)",
        "harm = planning - nothing (mission loss); twin harm = - sum of the twin's gains;",
        "residual = harm - twin harm, which the lemma says is zero in expectation.",
        "",
    ]
    for name, part in conditions(rows):
        lines.append(name)
        for label, f in MEASURES.items():
            m, h, p = interval(np.array(list(by_system(part, f).values())))
            lines.append(f"  {label:18}{m:+8.4f} ±{h:7.4f}  p={p:.3f}")
        acting = np.mean([value(r, "decisions_acting") for r in part])
        lines.append(f"  decisions acting  {acting:6.2f}")
    lines.append("")
    lines.append("Pooled over the conditions, worlds as points (no inference):")
    harm, twin = MEASURES["harm"], MEASURES["twin harm"]
    h = np.array([harm(r) for r in rows])
    t = np.array([twin(r) for r in rows])
    lines.append(f"  correlation of harm and twin harm over worlds: {np.corrcoef(h, t)[0, 1]:.3f}")
    lines.append(f"  share of worlds where planning lost: {np.mean(h > 0):.3f}")
    negative = np.mean([value(r, "gain_planner") < 0 for r in rows if value(r, "decisions_acting")])
    lines.append(
        f"  share of acting worlds with a negative believed gain (mean loss): {negative:.3f}"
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
