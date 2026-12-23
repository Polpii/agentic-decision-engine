"""Draws the paper's figures as vector PDFs from the committed results.

Needs numpy, scipy and matplotlib (matplotlib is not a dependency of the engine).
Usage: python paper/figures.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).parent / "figures"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.edgecolor": "#b8b8b8",
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def interval(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), float(student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wrong_simulator() -> None:
    """Extra loss over the informed planner as the hidden overload grows."""
    judged = rows(RESULTS / "wrong-simulator" / "judgement.csv")
    searched = rows(RESULTS / "wrong-simulator" / "search-judgement.csv")
    series = [
        ("Trusts the map", judged, "naive", ORANGE, "-"),
        ("Does nothing", judged, "waiting", GREY, "--"),
        ("Systematic search, no LLM", searched, "search", BLUE, "-"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    levels = (1, 2, 3)
    for label, data, arm, color, style in series:
        stats = [
            interval(
                [
                    float(r[arm]) - float(r["informed"])
                    for r in data
                    if r["error"] == "rebound" and int(r["level"]) == k
                ]
            )
            for k in levels
        ]
        means, halves = zip(*stats, strict=True)
        ax.errorbar(
            levels, means, yerr=halves, color=color, linestyle=style, marker="o",
            markersize=4, linewidth=1.6, capsize=0, elinewidth=1, alpha=0.95, label=label,
        )  # fmt: skip
    ax.axhline(0, color="#b8b8b8", linewidth=0.8)
    ax.set_xticks(levels, ["Weak", "Medium", "Strong"])
    ax.set_xlabel("Strength of the hidden overload")
    ax.set_ylabel("Extra loss vs. informed planner")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "wrong-simulator.pdf", bbox_inches="tight")
    plt.close(fig)


def meaningful() -> None:
    """Extra loss over the informed planner, per system first, for causes written blind."""
    data = rows(RESULTS / "meaningful" / "judgement.csv")
    by_system: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in data:
        by_system[r["system"]].append(r)
    arms = [
        ("Does nothing", "waiting", GREY),
        ("Ignores the causes", "naive", BLUE),
        ("Learns them with the search", "search", ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(3.8, 1.5))
    for y, (_, arm, color) in enumerate(reversed(arms)):
        per = [
            np.mean([float(r[arm]) - float(r["informed"]) for r in v]) for v in by_system.values()
        ]
        m, h = interval(np.array(per))
        ax.errorbar([m], [y], xerr=[h], color=color, marker="o", markersize=5, linewidth=0,
                    elinewidth=2, capsize=0)  # fmt: skip
        ax.annotate(f"{m:+.4f}", (m + h, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=MUTED)  # fmt: skip
    ax.axvline(0, color="#b8b8b8", linewidth=0.8)
    ax.set_yticks(range(len(arms)), [a[0] for a in reversed(arms)])
    ax.set_xlabel("Extra loss vs. informed planner")
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "meaningful.pdf", bbox_inches="tight")
    plt.close(fig)


def generality() -> None:
    """Full-strength rebound in the nine conditions of the replication."""
    data = [
        r for r in rows(RESULTS / "generality" / "judgement.csv")
        if r["error"] == "rebound" and int(r["level"]) == 3
    ]  # fmt: skip
    names = {"greedy_mc": "Greedy", "cem": "Cross-entropy", "milp": "Integer prog."}
    cells = [(p, u) for p in names for u in ("0.2", "0.4", "0.6")]
    series = [
        ("Trusts the map, vs. doing nothing", "naive", "waiting", ORANGE, 0.17),
        ("Search, vs. informed planner", "search", "informed", BLUE, -0.17),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for label, arm, reference, color, shift in series:
        for y, (p, u) in enumerate(cells):
            part = [r for r in data if r["planner"] == p and r["uncertainty"] == u]
            m, h = interval(np.array([float(r[arm]) - float(r[reference]) for r in part]))
            ax.errorbar([m], [y + shift], xerr=[h], color=color, marker="o", markersize=3.5,
                        linewidth=0, elinewidth=1.5, capsize=0,
                        label=label if y == 0 else None)  # fmt: skip
    ax.axvline(0, color="#b8b8b8", linewidth=0.8)
    ax.set_yticks(range(len(cells)), [f"{names[p]}, noise {u}" for p, u in cells])
    ax.invert_yaxis()
    ax.set_xlabel("Difference in mission loss")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "generality.pdf", bbox_inches="tight")
    plt.close(fig)


def main_study() -> None:
    """Mean mission loss per strategy over 3,600 missions."""
    names = {
        "noop": "No intervention", "rule_based": "Runbook rules", "greedy_mc": "Greedy Monte Carlo",
        "milp": "Integer programming", "cem": "Cross-entropy search", "llm_only": "Reasoner alone",
        "single_agent": "Single agent", "multi_agent": "Multi-agent team", "hybrid": "Hybrid",
        "clairvoyant": "Clairvoyant (reference)",
    }  # fmt: skip
    losses: dict[str, list[float]] = defaultdict(list)
    for r in rows(RESULTS / "uncertainty-study" / "runs.csv"):
        losses[r["strategy"]].append(float(r["loss"]))
    order = sorted(losses, key=lambda s: -np.mean(losses[s]))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for y, s in enumerate(order):
        m, h = interval(np.array(losses[s]))
        color = GREY if s in ("noop", "clairvoyant") else (ORANGE if s == "hybrid" else BLUE)
        ax.errorbar([m], [y], xerr=[h], color=color, marker="o", markersize=4, linewidth=0,
                    elinewidth=1.5, capsize=0)  # fmt: skip
    ax.axvline(np.mean(losses["noop"]), color=GREY, linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(order)), [names[s] for s in order])
    ax.set_xlabel("Mean mission loss")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "main-study.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (wrong_simulator, generality, meaningful, main_study):
        draw()
        print(f"wrote paper/figures/{draw.__name__.replace('_', '-')}.pdf")
