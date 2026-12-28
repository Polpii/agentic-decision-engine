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
AQUA = "#00b894"
DIRECTION = RESULTS / "direction" / "judgement.csv"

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
    # The search's margin, fixed in advance.
    ax.axvline(0.010, color=BLUE, linewidth=0.8, linestyle=":")
    ax.set_yticks(range(len(cells)), [f"{names[p]}, noise {u}" for p, u in cells])
    ax.invert_yaxis()
    ax.set_xlabel("Difference in mission loss")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "generality.pdf", bbox_inches="tight")
    plt.close(fig)


def by_system(data: list[dict[str, str]], value) -> dict[str, float]:  # type: ignore[no-untyped-def]
    groups: dict[str, list[float]] = defaultdict(list)
    for r in data:
        groups[r["system"]].append(value(r))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def direction() -> None:
    """Harm against doing nothing: per cell at full strength, and against measured optimism."""
    data = rows(DIRECTION)

    def harm(r: dict[str, str]) -> float:
        return float(r["naive"]) - float(r["waiting"])

    cells = [
        ("Missing rebound", "rebound", "missing", ORANGE),
        ("Phantom remote", "remote", "phantom", ORANGE),
        ("Phantom rebound", "rebound", "phantom", BLUE),
        ("Missing remote", "remote", "missing", BLUE),
        ("Missing storm", "storm", "missing", GREY),
        ("Phantom storm", "storm", "phantom", GREY),
    ]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.9, 2.9), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    for y, (_label, error, way, color) in enumerate(cells):
        part = [
            r for r in data if r["error"] == error and r["direction"] == way and r["level"] == "3"
        ]
        m, h = interval(np.array(list(by_system(part, harm).values())))
        left.errorbar([m], [y], xerr=[h], color=color, marker="o", markersize=4, linewidth=0,
                      elinewidth=1.5, capsize=0)  # fmt: skip
    left.axvline(0, color="#b8b8b8", linewidth=0.8)
    left.set_yticks(range(len(cells)), [c[0] for c in cells])
    left.invert_yaxis()
    left.set_xlabel("Loss minus doing nothing (systems as unit)")
    left.spines["left"].set_visible(False)
    left.tick_params(axis="y", length=0)
    left.set_title("Full strength. Orange: flatters acting", fontsize=8, color=INK, loc="left")
    colors = {"rebound": ORANGE, "remote": BLUE, "storm": AQUA}
    for error, color in colors.items():
        for way, face in (("missing", color), ("phantom", "white")):
            part = [r for r in data if r["error"] == error and r["direction"] == way]
            for level in ("1", "2", "3"):
                sub = [r for r in part if r["level"] == level]
                o = by_system(sub, lambda r: float(r["optimism"]))
                h = by_system(sub, harm)
                right.scatter([o[k] for k in h], [h[k] for k in h], s=9, facecolors=face,
                              edgecolors=color, linewidths=0.8,
                              label=f"{way} {error}" if level == "1" else None)  # fmt: skip
    right.axhline(0, color="#b8b8b8", linewidth=0.8)
    right.axvline(0, color="#b8b8b8", linewidth=0.8)
    right.set_xlabel(r"Measured optimism about acting, $b(\varnothing) - b(\hat a)$")
    right.set_ylabel("Loss minus doing nothing")
    right.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                 handletextpad=0.2, columnspacing=0.8)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "direction.pdf", bbox_inches="tight")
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


SELF_CHECK = RESULTS / "self-check" / "evaluation.csv"


def self_check(path: Path = SELF_CHECK) -> None:
    """The self-check against the twin's optimism, and what the gate does, by condition."""
    data = rows(path)
    conditions = [
        ("No error", "none", "none"),
        ("Missing storm", "storm", "missing"),
        ("Phantom storm", "storm", "phantom"),
        ("Missing remote", "remote", "missing"),
        ("Phantom remote", "remote", "phantom"),
        ("Missing rebound", "rebound", "missing"),
        ("Phantom rebound", "rebound", "phantom"),
    ]

    def f(r: dict[str, str], k: str) -> float:
        return float(r[k])

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.9, 2.8), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    for label, error, way in conditions:
        part = [r for r in data if r["error"] == error and r["direction"] == way]
        o = by_system(part, lambda r: f(r, "gain_planner") - f(r, "gain_world"))
        c = by_system(part, lambda r: f(r, "self_check"))
        color = ORANGE if label == "Missing rebound" else (BLUE if way == "phantom" else GREY)
        face = color if way != "phantom" else "white"
        legend = {
            "Missing rebound": "Missing rebound",
            "No error": "No error, other missing",
            "Phantom storm": "Phantom causes",
        }.get(label)
        left.scatter([o[k] for k in c], [c[k] for k in c], s=12, facecolors=face, edgecolors=color,
                     linewidths=0.8, label=legend)  # fmt: skip
    left.axhline(0, color="#b8b8b8", linewidth=0.8)
    left.axvline(0, color="#b8b8b8", linewidth=0.8)
    left.set_xlabel("Optimism measured by the twin")
    left.set_ylabel("Self-check (no twin)")
    left.set_title("One point per system and condition", fontsize=8, color=INK, loc="left")
    left.legend(frameon=False, fontsize=6.5, loc="upper left")
    for y, (_label, error, way) in enumerate(conditions):
        part = [r for r in data if r["error"] == error and r["direction"] == way]
        for dy, (a, color) in ((-0.15, ("naive", ORANGE)), (0.15, ("gated", BLUE))):
            m, h = interval(
                np.array(list(by_system(part, lambda r, a=a: f(r, a) - f(r, "waiting")).values()))
            )
            name = "Search" if a == "naive" else "Gated search"
            right.errorbar([m], [y + dy], xerr=[h], color=color, marker="o", markersize=3.5,
                           linewidth=0, elinewidth=1.3, capsize=0,
                           label=name if y == 0 else None)  # fmt: skip
    right.axvline(0, color="#b8b8b8", linewidth=0.8)
    right.set_yticks(range(len(conditions)), [c[0] for c in conditions])
    right.invert_yaxis()
    right.set_xlabel("Loss minus doing nothing")
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0)
    right.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "self-check.pdf", bbox_inches="tight")
    plt.close(fig)


BLIND = RESULTS / "blind-caution" / "evaluation.csv"


def caution(path: Path = BLIND) -> None:
    """Each cautious arm's price where nothing is hidden against what it saves: for the error the
    plan triggers, on the eight systems where it did harm (left), and for the fear it acts on, on
    the written systems where it did harm (right)."""
    data: list[dict[str, object]] = [dict(r) for r in rows(path)]
    for r in data:  # the matched random control of research/blind_caution.py, leave one out
        same = [o for o in data if o["system"] == r["system"] and o["seed"] != r["seed"]
                and o["error"] == r["error"] and o["direction"] == r["direction"]]  # fmt: skip
        shares = {s: np.mean([float(o["probe_stopped_at"]) == s for o in same]) if same else 0.0
                  for s in (6, 12, 18)}  # fmt: skip
        loss = sum(q * float(r[f"stop{s}"]) for s, q in shares.items())
        r["matched_probe"] = loss + (1 - sum(shares.values())) * float(r["start"])

    def gap(family: str, condition: str, arm: str) -> float:
        part = [r for r in data if r["family"] == family
                and ((r["error"] == "none" and condition == "none")
                     or f"{r['direction']} {r['error']}" == condition)]  # fmt: skip
        return float(
            np.mean(list(by_system(part, lambda r: float(r["search"]) - float(r[arm])).values()))
        )

    blind = [
        "capped",
        "penalty1",
        "penalty2",
        "penalty3",
        "penalty4",
        "confident1",
        "confident2",
        "never",
    ]
    names = {"capped": "cap", "penalty1": "", "penalty2": "", "penalty3": "", "penalty4": "price",
             "confident1": "conf.", "confident2": "conf.", "never": "never"}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, family, condition, title in (
        (
            axes[0],
            "eight",
            "missing rebound",
            "Error the plan triggers: missing rebound, 8 systems",
        ),
        (axes[1], "written", "phantom remote", "Fear the plan acts on: phantom remote, 24 systems"),
    ):
        arms = [*blind, "probe", "matched_probe", "start", "stop6"]
        price = {a: -gap(family, "none", a) for a in arms}
        saved = {a: gap(family, condition, a) for a in arms}
        line = ["penalty1", "penalty2", "penalty3", "penalty4"]
        ax.plot([price[a] for a in line], [saved[a] for a in line], color=BLUE, linewidth=1.2,
                marker="s", markersize=4, label="price on isolating")  # fmt: skip
        for a in ("capped", "confident1", "confident2", "never"):
            ax.plot(price[a], saved[a], color=BLUE, marker="D" if a != "never" else "X",
                    markersize=4.5, linewidth=0)  # fmt: skip
            ax.annotate(names[a], (price[a], saved[a]), textcoords="offset points",
                        xytext=(4, -8), fontsize=6.5, color=INK)  # fmt: skip
        ax.annotate("price", (price["penalty4"], saved["penalty4"]), textcoords="offset points",
                    xytext=(4, 3) if family == "eight" else (-24, -1), fontsize=6.5,
                    color=INK)  # fmt: skip
        ax.plot([price["start"], price["stop6"]], [saved["start"], saved["stop6"]], color=GREY,
                linestyle="--", linewidth=1.2, label="random stop, any rate")  # fmt: skip
        ax.plot(price["matched_probe"], saved["matched_probe"], color=GREY, marker="o",
                markersize=5, linewidth=0, label="random stop, probe's rate")  # fmt: skip
        ax.plot(price["probe"], saved["probe"], color=ORANGE, marker="*", markersize=10,
                linewidth=0, markeredgecolor="white", markeredgewidth=0.6,
                label="probe")  # fmt: skip
        ax.annotate("probe", (price["probe"], saved["probe"]), textcoords="offset points",
                    xytext=(5, 4), fontsize=7, color=INK, weight="bold")  # fmt: skip
        ax.axhline(0, color="#b8b8b8", linewidth=0.8)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("Price with no error (loss above the search)")
    axes[0].set_ylabel("Loss saved against the search")
    axes[0].legend(frameon=False, fontsize=6.3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "caution.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (wrong_simulator, generality, direction, meaningful, self_check, caution):
        draw()
        print(f"wrote paper/figures/{draw.__name__.replace('_', '-')}.pdf")
