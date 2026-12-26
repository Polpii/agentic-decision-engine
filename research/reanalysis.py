"""Analyses of committed results asked for by the third and fourth rounds of reviews, all post hoc.

Usage: python research/reanalysis.py
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student

RESULTS = Path(__file__).parents[1] / "results"
RNG = np.random.default_rng(20261225)


def read(path: str) -> list[dict[str, str]]:
    with (RESULTS / path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def interval(x: np.ndarray) -> tuple[float, float, float]:
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return (
        m,
        float(student.ppf(0.975, len(x) - 1) * se),
        float(2 * student.sf(abs(m) / se, len(x) - 1)),
    )


def by(rows, key, f) -> dict[str, float]:  # type: ignore[no-untyped-def]
    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(f(r))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def sign_flip(x: np.ndarray) -> float:
    """Exact one-sided p of mean < 0 by flipping signs (all 2^n)."""
    observed = x.mean()
    flips = [np.mean(x * np.array(s)) for s in itertools.product((1, -1), repeat=len(x))]
    return float(np.mean(np.array(flips) <= observed + 1e-15))


def first_study() -> None:
    rows = [r for r in read("wrong-simulator/judgement.csv") if r["error"] == "rebound"]
    print("First study, rebound harm (naive - waiting), systems as the unit:")
    for level in ("1", "2", "3"):
        part = [r for r in rows if r["level"] == level]
        s = by(part, "environment", lambda r: float(r["naive"]) - float(r["waiting"]))
        m, h, p = interval(np.array(list(s.values())))
        print(f"  level {level}: {m:+.3f} ± {h:.3f} (p={p:.2f}, {len(s)} systems)")


def direction() -> None:
    rows = read("direction/judgement.csv")
    pr = [
        r
        for r in rows
        if r["error"] == "rebound" and r["level"] == "3" and r["direction"] == "phantom"
    ]
    clean = {(r["system"], r["seed"]): r for r in rows if r["error"] == "none"}
    same = np.mean(
        [
            abs(float(r["naive"]) - float(clean[(r["system"], r["seed"])]["no_isolation"])) < 1e-9
            for r in pr
        ]
    )
    print(f"Direction: phantom rebound 3 equals never isolating in {same:.1%} of worlds")
    mr = [
        r
        for r in rows
        if r["error"] == "rebound" and r["level"] == "3" and r["direction"] == "missing"
    ]
    s = np.array(list(by(mr, "system", lambda r: float(r["naive"]) - float(r["waiting"])).values()))
    print(
        f"  missing rebound 3: system SD {s.std(ddof=1):.3f}, "
        f"SE {s.std(ddof=1) / np.sqrt(len(s)):.4f}"
    )
    # Mark 3 without cells where the planner never acted (optimism exactly zero)
    cells: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for r in rows:
        if r["error"] != "none":
            cells.setdefault((r["system"], r["error"], r["level"], r["direction"]), []).append(r)
    harm = np.array(
        [np.mean([float(r["naive"]) - float(r["waiting"]) for r in v]) for v in cells.values()]
    )
    opt = np.array([np.mean([float(r["optimism"]) for r in v]) for v in cells.values()])
    size = np.array([np.mean([float(r["size"]) for r in v]) for v in cells.values()])
    keep = opt != 0
    print(
        f"  Mark 3 without the {int((~keep).sum())} cells of zero optimism: rho(harm, optimism) "
        f"{spearmanr(harm[keep], opt[keep])[0]:.2f}, "
        f"rho(harm, size) {spearmanr(harm[keep], size[keep])[0]:.2f}"
    )


def recovered(part: list[dict[str, str]]) -> float:
    lost = sum(float(r["naive"]) - float(r["reference"]) for r in part)
    return sum(float(r["naive"]) - float(r["search"]) for r in part) / lost


def robustness() -> None:
    rows = read("search-robustness/judgement.csv")
    print("Search robustness, recovered with a bootstrap over systems (2000 draws):")
    for variant in sorted({r["variant"] for r in rows}):
        part = [r for r in rows if r["variant"] == variant]
        systems = sorted({r["system"] for r in part})
        if abs(sum(float(r["naive"]) - float(r["reference"]) for r in part)) < 1e-9:
            continue
        groups = {s: [r for r in part if r["system"] == s] for s in systems}
        draws = []
        for _ in range(2000):
            pick = RNG.choice(systems, len(systems))
            draws.append(recovered([r for s in pick for r in groups[s]]))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"  {variant:28} {recovered(part):6.1%} [{lo:.0%}, {hi:.0%}]")


def isolation() -> None:
    rows = read("isolation-repair/judgement.csv")
    print(
        "Isolation repair, search - never: exact sign-flip p over six systems, and the cause found"
    )
    ps = {}
    for variant in (
        "overload on generators only",
        "overload on generators, reactive operators",
        "overload after a generator is isolated",
    ):
        part = [r for r in rows if r["variant"] == variant]
        x = np.array(
            list(by(part, "system", lambda r: float(r["search"]) - float(r["never"])).values())
        )
        ps[variant] = sign_flip(x)
        exact = np.mean([r["found"] == "isolated -> any neighbour -> a generator" for r in part])
        generator = np.mean([r["found"].endswith("a generator") for r in part])
        print(
            f"  {variant:45} p={ps[variant]:.4f}; negative on {int((x < 0).sum())}/6; "
            "exact sentence "
            f"{exact:.0%}, any sentence ending at a generator {generator:.0%}"
        )
    order = sorted(ps, key=ps.get)  # type: ignore[arg-type]
    worst = 0.0
    for k, v in enumerate(order):
        worst = max(worst, min(1.0, ps[v] * (len(order) - k)))
        print(f"  Holm on exact p: {v}: {worst:.4f}")


def physics_first() -> None:
    rows = read("physical-grids/evaluation.csv")
    for k in ("0.1", "0.4"):
        part = [r for r in rows if r["strength"] == k]
        opt = np.array([float(r["naive_optimism"]) for r in part])
        harm = np.array([float(r["naive"]) - float(r["waiting"]) for r in part])
        shed = np.array([float(r["naive_shed"]) - float(r["waiting_shed"]) for r in part])
        print(
            f"First physics study, k={k}: optimism > 0 in {np.mean(opt > 0):.1%} of all worlds, "
            f"{np.mean(opt[harm > 0.02] > 0):.1%} where harm > 0.02; "
            "naive shed less than nothing in "
            f"{np.mean(shed[harm > 0] < 0):.0%} of the worlds where it lost in mission loss"
        )


if __name__ == "__main__":
    first_study()
    direction()
    robustness()
    isolation()
    physics_first()
