"""Marks of the open-model study, from the folders results/open-models-<label>/runs.csv.

The plan and the marks are in docs/open-models.md. The surrogate folder is the reference for mark 2.

Usage: python research/open_models.py [RESULTS_FOLDER]
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROLES = ("llm_only", "single_agent", "multi_agent", "hybrid")
MATCH = 0.010  # a hybrid matches search if its interval lies inside plus or minus this
FORMAT = 0.10  # agent turns replaced by the safe default, per decision, above which a role fails


def load(folder: Path) -> dict[str, dict[tuple[str, int, str], dict[str, str]]]:
    """Rows of each reasoner, keyed by (environment, seed, strategy)."""
    out = {}
    for runs in sorted(folder.glob("open-models-*/runs.csv")):
        label = runs.parent.name.removeprefix("open-models-")
        with runs.open(encoding="utf-8") as f:
            out[label] = {
                (r["environment"], int(r["seed"]), r["strategy"]): r for r in csv.DictReader(f)
            }
    return out


def paired(a: dict, b: dict, sa: str, sb: str) -> np.ndarray:
    worlds = sorted({(e, s) for e, s, _ in a} & {(e, s) for e, s, _ in b})
    return np.array([float(a[e, s, sa]["loss"]) - float(b[e, s, sb]["loss"]) for e, s in worlds])


def interval(x: np.ndarray) -> tuple[float, float, float]:
    error_of_mean = x.std(ddof=1) / len(x) ** 0.5
    half = float(student.ppf(0.975, len(x) - 1) * error_of_mean)
    p = float(2 * student.sf(abs(x.mean()) / max(error_of_mean, 1e-12), len(x) - 1))
    return float(x.mean()), half, p


def holm(p: list[float]) -> list[float]:
    adjusted, worst = [0.0] * len(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        worst = max(worst, min(1.0, p[i] * (len(p) - k)))
        adjusted[i] = worst
    return adjusted


def report(results: dict) -> str:
    models = [m for m in results if m != "surrogate"]
    lines = ["Mark 1: hybrid minus greedy_mc, per model (Holm over models)"]
    tests = [interval(paired(results[m], results[m], "hybrid", "greedy_mc")) for m in models]
    adjusted = holm([t[2] for t in tests])
    for m, (mean, half, _), q in zip(models, tests, adjusted, strict=True):
        if mean < 0 and q < 0.05:
            verdict = "beats search"
        elif mean - half > -MATCH and mean + half < MATCH:
            verdict = "matches search"
        else:
            verdict = "worse" if mean - half > 0 else "undecided"
        lines.append(f"  {m:28} {mean:+.4f} ± {half:.4f}  Holm p={q:.4f}  {verdict}")

    lines.append("\nMark 2: model minus rule-based stand-in, per role (Holm over all pairs)")
    pairs = [(m, r) for m in models for r in ROLES]
    tests = [interval(paired(results[m], results["surrogate"], r, r)) for m, r in pairs]
    adjusted = holm([t[2] for t in tests])
    for (m, r), (mean, half, _), q in zip(pairs, tests, adjusted, strict=True):
        lines.append(f"  {m:28} {r:13} {mean:+.4f} ± {half:.4f}  Holm p={q:.4f}")

    lines.append("\nMark 3: agent turns replaced by the safe default, per decision")
    for m in models:
        for r in ROLES:
            rows = [v for (_, _, s), v in results[m].items() if s == r]
            decisions = sum(float(v["decisions"]) for v in rows) or 1.0
            rate = sum(float(v.get("agent_fallbacks", 0) or 0) for v in rows) / decisions
            flag = "FAILS FORMAT" if rate > FORMAT else "ok"
            lines.append(f"  {m:28} {r:13} {rate:6.3f}  {flag}")
    return "\n".join(lines)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1] / "results"
    print(report(load(folder)))
