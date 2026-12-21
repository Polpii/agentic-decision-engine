"""Draws the README figures from the committed results, as plain SVG in a light and a dark version.

Usage: python research/figures.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results" / "wrong-simulator"
OUT = ROOT / "docs" / "images"

THEMES = {
    "light": {
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e4e4e4",
        "axis": "#b8b8b8",
        "surface": "#ffffff",
        "reference": "#8a8a8a",
        "map": "#f47230",
        "search": "#257de0",
    },
    "dark": {
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2c2f36",
        "axis": "#4a4e57",
        "surface": "#0d1117",
        "reference": "#8b8f98",
        "map": "#e76624",
        "search": "#338ced",
    },
}
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"


def gaps(path: Path, arm: str, error: str) -> list[tuple[float, float]]:
    """Mean extra loss over the informed planner, and its 95% half-interval, per level."""
    by_level: dict[int, list[float]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["error"] == error:
                by_level[int(row["level"])].append(float(row[arm]) - float(row["informed"]))
    out = []
    for level in (1, 2, 3):
        x = np.array(by_level[level])
        half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        out.append((float(x.mean()), float(half)))
    return out


def rebound_figure(theme: str) -> str:
    c = THEMES[theme]
    series = [
        ("Trusts the map", "map", gaps(RESULTS / "judgement.csv", "naive", "rebound")),
        ("Doing nothing", "reference", gaps(RESULTS / "judgement.csv", "waiting", "rebound")),
        (
            "Systematic search, no LLM",
            "search",
            gaps(RESULTS / "search-judgement.csv", "search", "rebound"),
        ),
    ]
    width, height = 760, 440
    left, right, top, bottom = 78, 540, 112, 368
    low, high = -0.02, 0.12
    xs = [left + 46, (left + right) / 2, right - 46]

    def y(v: float) -> float:
        return top + (high - v) / (high - low) * (bottom - top)

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT}" role="img" '
        'aria-label="Extra loss as the hidden cause gets stronger: trusting the map ends above '
        'doing nothing, while a systematic search stays near zero">',
        f'<rect width="{width}" height="{height}" fill="{c["surface"]}"/>',
        f'<text x="28" y="38" font-size="18" font-weight="600" fill="{c["text"]}">'
        "Trusting a simulator that misses a cause can be worse than doing nothing</text>",
        f'<text x="28" y="62" font-size="13" fill="{c["muted"]}">Extra loss against a planner '
        "that knows the true cause. Hidden cause: isolating a node overloads its "
        "neighbours.</text>",
        f'<text x="28" y="80" font-size="13" fill="{c["muted"]}">Judged once on reserved seeds, '
        "120 missions per point, 95% intervals. Lower is better.</text>",
    ]
    for tick in (0.0, 0.04, 0.08, 0.12):
        ty = y(tick)
        stroke, w = (c["axis"], 1.2) if tick == 0 else (c["grid"], 1)
        p.append(
            f'<line x1="{left}" x2="{right}" y1="{ty:.1f}" y2="{ty:.1f}" '
            f'stroke="{stroke}" stroke-width="{w}"/>'
        )
        label = "0" if tick == 0 else f"+{tick:.2f}"
        p.append(
            f'<text x="{left - 10}" y="{ty + 4:.1f}" font-size="12" text-anchor="end" '
            f'fill="{c["muted"]}">{label}</text>'
        )
    for x, name in zip(xs, ("Weak", "Medium", "Strong"), strict=True):
        p.append(
            f'<text x="{x:.1f}" y="{bottom + 24}" font-size="13" text-anchor="middle" '
            f'fill="{c["text"]}">{name}</text>'
        )
    p.append(
        f'<text x="{(left + right) / 2:.1f}" y="{bottom + 48}" font-size="12" '
        f'text-anchor="middle" fill="{c["muted"]}">Strength of the hidden cause</text>'
    )

    ends = []
    for label, key, points in series:
        color = c[key]
        dash = ' stroke-dasharray="5 4"' if key == "reference" else ""
        path = " ".join(
            f"{'M' if k == 0 else 'L'}{x:.1f},{y(m):.1f}"
            for k, (x, (m, _)) in enumerate(zip(xs, points, strict=True))
        )
        for x, (m, half) in zip(xs, points, strict=True):
            p.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y(m - half):.1f}" y2="{y(m + half):.1f}" '
                f'stroke="{color}" stroke-width="1.5" stroke-linecap="round" opacity="0.55"/>'
            )
        p.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" '
            f'stroke-linejoin="round"{dash}/>'
        )
        for x, (m, _) in zip(xs, points, strict=True):
            p.append(
                f'<circle cx="{x:.1f}" cy="{y(m):.1f}" r="5" fill="{color}" '
                f'stroke="{c["surface"]}" stroke-width="2"/>'
            )
        ends.append((y(points[-1][0]), label, color, points[-1][0]))

    # Direct labels at the right end, nudged apart so they never collide.
    ends.sort()
    placed: list[float] = []
    for ty, label, color, value in ends:
        ty = max(ty, placed[-1] + 42) if placed else ty
        placed.append(ty)
        lx = right + 22
        p.append(
            f'<line x1="{lx}" x2="{lx + 14}" y1="{ty:.1f}" y2="{ty:.1f}" stroke="{color}" '
            'stroke-width="3" stroke-linecap="round"/>'
        )
        p.append(
            f'<text x="{lx + 22}" y="{ty + 4:.1f}" font-size="13" font-weight="600" '
            f'fill="{c["text"]}">{label}</text>'
        )
        p.append(
            f'<text x="{lx + 22}" y="{ty + 21:.1f}" font-size="12" fill="{c["muted"]}">'
            f"{value:+.3f} at strong</text>"
        )
    p.append("</svg>")
    return "\n".join(p) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (OUT / f"wrong-simulator-{theme}.svg").write_text(rebound_figure(theme), encoding="utf-8")
        print(f"wrote docs/images/wrong-simulator-{theme}.svg")


if __name__ == "__main__":
    main()
