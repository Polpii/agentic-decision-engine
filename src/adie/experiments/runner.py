"""Reproducible experiments: a YAML design in, raw runs, statistics and provenance out.

Output folder:

* ``runs.csv``      one row per mission, nothing aggregated or filtered
* ``summary.json``  statistics computed from ``runs.csv`` only
* ``manifest.json`` design, reasoner, code hash, library versions, machine, duration
* ``report.md``     the same numbers as text
"""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import os
import platform
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from adie.agents.providers import get_reasoner
from adie.core.objective import cvar
from adie.environments import ENVIRONMENTS
from adie.experiments.stats import bootstrap_ci, holm, signed_rank_p
from adie.policy.engine import Constraints
from adie.runtime.mission import MissionConfig, run_mission
from adie.strategies.registry import AGENTIC, STRATEGIES

NUMERIC = (
    "uncertainty", "seed", "loss", "failed_share", "peak_failed_share", "availability",
    "final_availability", "spent", "decisions", "actions", "violations_proposed",
    "plans_corrected", "approvals_requested", "agent_fallbacks", "decision_latency_ms", "rollouts",
    "llm_calls", "input_tokens", "output_tokens", "cost_usd",
)  # fmt: skip


class ExperimentDesign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,60}$")
    question: str
    environments: list[str] = Field(default_factory=lambda: list(ENVIRONMENTS))
    uncertainty: list[float]
    seeds: int = Field(ge=2, le=1000)
    first_seed: int = 1000
    strategies: list[str]
    treatment: str = Field(default="hybrid", description="Compared with every other strategy.")
    reasoner: str = "surrogate"
    size: int = 32
    steps: int = 24
    epoch_len: int = 6
    constraints: Constraints = Field(default_factory=Constraints)

    @model_validator(mode="after")
    def _check(self) -> ExperimentDesign:
        unknown = [s for s in self.strategies if s not in STRATEGIES]
        if unknown:
            raise ValueError(f"unknown strategies {unknown}")
        for needed in (self.treatment, "noop"):
            if needed not in self.strategies:
                raise ValueError(f"strategies must include {needed!r}")
        return self

    def missions(self, environment: str, uncertainty: float, seed: int) -> list[MissionConfig]:
        return [
            MissionConfig(
                environment=environment,
                uncertainty=uncertainty,
                seed=seed,
                size=self.size,
                steps=self.steps,
                epoch_len=self.epoch_len,
                strategy=s,
                reasoner=self.reasoner if s in AGENTIC else "surrogate",
                constraints=self.constraints,
            )
            for s in self.strategies
        ]


def load_design(path: Path) -> ExperimentDesign:
    return ExperimentDesign(**yaml.safe_load(path.read_text("utf-8")))


def _run_block(design: ExperimentDesign, env: str, u: float, seed: int) -> list[dict[str, Any]]:
    """All strategies on one world. Keeping them in one process also makes timings comparable."""
    rows = []
    for config in design.missions(env, u, seed):
        result = run_mission(config).result
        assert result is not None
        row = {"environment": env, "uncertainty": u, "seed": seed, "strategy": config.strategy}
        row |= result.model_dump(exclude={"usage"}) | result.usage.model_dump()
        rows.append(row)
    return rows


def run_experiment(
    design: ExperimentDesign,
    out_dir: Path,
    *,
    workers: int | None = None,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> dict[str, Any]:
    blocks = [
        (env, u, design.first_seed + k)
        for k in range(design.seeds)
        for env in design.environments
        for u in design.uncertainty
    ]
    if get_reasoner(design.reasoner).is_llm:
        workers = min(workers or 2, 4)  # stay well below provider rate limits
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    # One BLAS thread per worker: the matrices are small and oversubscription is slower.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn) as pool:
        futures = [pool.submit(_run_block, design, *block) for block in blocks]
        for done, future in enumerate(as_completed(futures), 1):
            rows += future.result()
            progress(done, len(blocks))
    order = {s: k for k, s in enumerate(design.strategies)}
    rows.sort(key=lambda r: (r["environment"], r["uncertainty"], r["seed"], order[r["strategy"]]))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    reasoner = get_reasoner(design.reasoner)
    manifest = {
        "design": design.model_dump(),
        "reasoner": {"spec": reasoner.spec, "label": reasoner.label, "is_llm": reasoner.is_llm},
        "missions": len(rows),
        "duration_s": round(time.perf_counter() - start, 1),
        "workers": workers,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_sha256": code_hash(),
        "runs_sha256": hashlib.sha256((out_dir / "runs.csv").read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ("numpy", "scipy", "langchain-core", "langgraph")}
        | {"python": platform.python_version()},
        "platform": platform.platform(),
    }
    _write_json(out_dir / "manifest.json", manifest)
    return analyse(out_dir)


def analyse(out_dir: Path) -> dict[str, Any]:
    """Recompute the statistics and the report from ``runs.csv``."""
    manifest = json.loads((out_dir / "manifest.json").read_text("utf-8"))
    design = ExperimentDesign(**manifest["design"])
    with (out_dir / "runs.csv").open(encoding="utf-8") as f:
        rows: list[dict[str, Any]] = [
            {k: float(v) if k in NUMERIC else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    summary = {
        "overall": _aggregate(rows, design),
        "by_environment": {
            e: _aggregate([r for r in rows if r["environment"] == e], design)
            for e in design.environments
        },
        "by_uncertainty": {
            str(u): _aggregate([r for r in rows if r["uncertainty"] == u], design)
            for u in design.uncertainty
        },
        "comparisons": _compare(rows, design),
    }
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "report.md").write_text(_report(design, manifest, summary), "utf-8", newline="\n")
    return {"manifest": manifest, "summary": summary}


def _units(rows: list[dict[str, Any]], strategy: str, field: str) -> dict[tuple[str, int], float]:
    """Mean per (environment, seed).

    The same seed gives the same world at every uncertainty level, so those runs are not
    independent. Averaging them first avoids overstating the sample size.
    """
    groups: dict[tuple[str, int], list[float]] = {}
    for r in rows:
        if r["strategy"] == strategy:
            groups.setdefault((r["environment"], int(r["seed"])), []).append(r[field])
    return {k: float(np.mean(v)) for k, v in groups.items()}


def _aggregate(rows: list[dict[str, Any]], design: ExperimentDesign) -> dict[str, Any]:
    def cell(r: dict[str, Any]) -> tuple[Any, ...]:
        return (r["environment"], r["uncertainty"], r["seed"])

    waiting = {cell(r): r for r in rows if r["strategy"] == "noop"}
    out = {}
    for s in design.strategies:
        own = [r for r in rows if r["strategy"] == s]

        def mean(field: str, own: list[dict[str, Any]] = own) -> float:
            return round(float(np.mean([r[field] for r in own])), 5)

        losses = np.array([r["loss"] for r in own])
        harm = [r["loss"] > waiting[cell(r)]["loss"] + 1e-9 for r in own]
        failed = float(np.mean([r["failed_share"] for r in own]))
        failed_waiting = float(np.mean([waiting[cell(r)]["failed_share"] for r in own]))
        low, high = bootstrap_ci(np.array(list(_units(rows, s, "loss").values())))
        out[s] = {
            "missions": len(own),
            "loss": mean("loss"),
            "loss_ci95": [round(low, 5), round(high, 5)],
            "loss_cvar90": round(cvar(losses), 5),
            "loss_sd": round(float(losses.std(ddof=1)), 5),
            "harm_rate": round(float(np.mean(harm)), 5),
            "failed_share": round(failed, 5),
            "risk_reduction": round(1 - failed / failed_waiting, 5) if failed_waiting else 0.0,
            "availability": mean("availability"),
            "spent": mean("spent"),
            "violations_per_mission": mean("violations_proposed"),
            "decision_latency_ms": mean("decision_latency_ms"),
            "rollouts": mean("rollouts"),
            "input_tokens": mean("input_tokens"),
            "output_tokens": mean("output_tokens"),
            "cost_usd": mean("cost_usd"),
        }
    return out


def _compare(rows: list[dict[str, Any]], design: ExperimentDesign) -> list[dict[str, Any]]:
    """Treatment minus each other strategy, on paired worlds. Negative favours the treatment."""
    mine = _units(rows, design.treatment, "loss")
    out: list[dict[str, Any]] = []
    for s in design.strategies:
        if s == design.treatment:
            continue
        other = _units(rows, s, "loss")
        d = np.array([mine[k] - other[k] for k in mine])
        low, high = bootstrap_ci(d)
        out.append(
            {
                "treatment": design.treatment,
                "against": s,
                "difference": round(float(d.mean()), 5),
                "ci95": [round(low, 5), round(high, 5)],
                "share_better": round(float(np.mean(d < -1e-9)), 4),
                "share_tied": round(float(np.mean(np.abs(d) <= 1e-9)), 4),
                "units": len(d),
                "p_value": signed_rank_p(d),
            }
        )
    for row, p in zip(out, holm([float(r["p_value"]) for r in out]), strict=True):
        row["p_holm"] = p
    return out


def _report(design: ExperimentDesign, manifest: dict[str, Any], summary: dict[str, Any]) -> str:
    titles = {s: STRATEGIES[s].title for s in design.strategies}
    lines = [
        f"# {design.name}",
        "",
        f"**Question.** {design.question}",
        "",
        f"**Reasoner.** {manifest['reasoner']['label']}. "
        + (
            ""
            if manifest["reasoner"]["is_llm"]
            else "Agentic rows measure orchestration around fixed rules. They are not evidence "
            "about language models."
        ),
        "",
        f"{manifest['missions']} missions: {len(design.environments)} environments, uncertainty "
        f"{design.uncertainty}, {design.seeds} seeds, {len(design.strategies)} strategies. "
        "Lower loss is better. Harm rate is the share of missions that ended worse than with no "
        "intervention on the same world.",
        "",
        "## Overall",
        "",
        "| Strategy | Loss | 95% CI | CVaR90 | Harm rate | Risk reduction | Availability "
        "| Violations / mission | Latency (ms) | Rollouts |",
        "|---|--:|:-:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for s, r in summary["overall"].items():
        low, high = r["loss_ci95"]
        lines.append(
            f"| {titles[s]} | {r['loss']:.4f} | {low:.4f} to {high:.4f} | {r['loss_cvar90']:.4f} "
            f"| {r['harm_rate']:.1%} | {r['risk_reduction']:.1%} | {r['availability']:.1%} "
            f"| {r['violations_per_mission']:.2f} | {r['decision_latency_ms']:.0f} "
            f"| {r['rollouts']:,.0f} |"
        )
    lines += [
        "",
        f"## {titles[design.treatment]} against each strategy",
        "",
        "Paired difference in loss. Negative favours "
        f"{titles[design.treatment]}. Intervals are bootstrapped over (environment, seed) "
        "units, p-values are Wilcoxon signed-rank with Holm correction.",
        "",
        "| Against | Difference | 95% CI | Better / tied / worse | p (Holm) |",
        "|---|--:|:-:|:-:|--:|",
    ]
    for c in summary["comparisons"]:
        worse = 1 - c["share_better"] - c["share_tied"]
        p = "< 0.0001" if c["p_holm"] < 1e-4 else f"{c['p_holm']:.4f}"
        lines.append(
            f"| {titles[c['against']]} | {c['difference']:+.4f} "
            f"| {c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f} "
            f"| {c['share_better']:.0%} / {c['share_tied']:.0%} / {worse:.0%} | {p} |"
        )
    for heading, key in (("environment", "by_environment"), ("uncertainty", "by_uncertainty")):
        columns = list(summary[key])
        lines += [
            "",
            f"## Mean loss by {heading}",
            "",
            "| Strategy | " + " | ".join(columns) + " |",
            "|---|" + "--:|" * len(columns),
        ]
        lines += [
            f"| {titles[s]} | "
            + " | ".join(f"{summary[key][c][s]['loss']:.4f}" for c in columns)
            + " |"
            for s in design.strategies
        ]
    lines += [
        "",
        "## Provenance",
        "",
        f"- Finished {manifest['finished_at']} in {manifest['duration_s']} s with "
        f"{manifest['workers']} workers on {manifest['platform']}. Latencies were measured "
        "under that load.",
        f"- Code SHA-256 `{manifest['code_sha256'][:16]}`, data SHA-256 "
        f"`{manifest['runs_sha256'][:16]}`.",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in manifest["versions"].items()) + ".",
        "",
    ]
    return "\n".join(lines)


def code_hash() -> str:
    """Hash of everything that can influence a result, so that studies name their code."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    folders = ("agents", "core", "environments", "experiments", "policy", "runtime", "strategies")
    files = (p for f in folders for p in (root / f).rglob("*") if p.suffix in (".py", ".yaml"))
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", "utf-8", newline="\n")
