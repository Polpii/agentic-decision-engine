"""Checks of the outage analysis asked for by the reviews, added after them (exploratory).

Same records and pairs as ``real_outages.py``. Three changes:

* distance: instead of "the two lines share a substation or not", the number of lines between them
  on the substation graph built from all line names (0 means a shared substation);
* chance: besides moving the records by whole years, move them by whole weeks (1 to 4, both ways),
  which keeps the time of day and the weekday, and nearly the season;
* intervals: 95% bootstrap over the 27 years, each pair counted in the year of its first outage.

Usage: python research/real_outages_checks.py FOLDER_WITH_PAGES
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from real_outages import SAME_CASCADE, SAME_EVENT, YEAR, load, pairs

WEEK = 7 * 24 * 60
OUT = Path(__file__).parents[1] / "results" / "wrong-simulator" / "real-outages-checks.json"
FAR = 3  # distances of 3 lines or more, or no path, are put together


def distances(places: dict[str, frozenset[str]]) -> dict[tuple[str, str], int]:
    """Lines between two lines on the substation graph: 0 if they share a substation."""
    near: dict[str, set[str]] = {}
    for ends in places.values():
        for a in ends:
            near.setdefault(a, set()).update(ends - {a})

    def hops(start: frozenset[str]) -> dict[str, int]:
        seen = dict.fromkeys(start, 0)
        queue = deque(start)
        while queue:
            a = queue.popleft()
            if seen[a] >= FAR:
                continue
            for b in near.get(a, ()):
                if b not in seen:
                    seen[b] = seen[a] + 1
                    queue.append(b)
        return seen

    reach = {line: hops(ends) for line, ends in places.items()}
    cache: dict[tuple[str, str], int] = {}

    def distance(one: str, two: str) -> int:
        key = (one, two)
        if key not in cache:
            seen = reach[one]
            cache[key] = min([seen[p] for p in places[two] if p in seen] or [FAR])
        return cache[key]

    return distance  # type: ignore[return-value]


def tally(times, lines, years, distance, moved, low, high):  # type: ignore[no-untyped-def]
    """Pairs of outages of different lines, per year of the first outage and per distance."""
    order = np.argsort(moved, kind="stable")
    out = np.zeros((int(years.max()) + 1, FAR + 1))
    for i, k in pairs(times, moved[order], low, high):
        one, two = lines[i], lines[order[k]]
        if one != two:
            out[years[i], min(distance(one, two), FAR)] += 1
    return out


def shares(observed: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """Share of the pairs beyond chance at each distance."""
    extra = np.clip(observed.sum(axis=0) - chance.sum(axis=0), 0, None)
    return extra / max(extra.sum(), 1e-9)


def main(folder: Path) -> None:
    times, names, places, _ = load(folder)
    keep = times >= 0
    times, lines = times[keep], [n for n, k in zip(names, keep, strict=True) if k]
    years = (times // YEAR).astype(int)
    span = int((times[-1] + 1) // YEAR)
    distance = distances(places)
    result: dict[str, object] = {
        "distance_classes": ["shared substation", "1 line", "2 lines", "3 or more, or none"]
    }
    rng = np.random.default_rng(0)
    for window, low, high in (
        ("together", -1e-6, SAME_EVENT),
        ("following", SAME_EVENT, SAME_CASCADE),
    ):
        observed = tally(times, lines, years, distance, times, low, high)
        by_year = np.mean(
            [
                tally(times, lines, years, distance, (times + s * YEAR) % (span * YEAR), low, high)
                for s in range(1, span, 3)
            ],
            axis=0,
        )
        by_week = np.mean(
            [
                tally(times, lines, years, distance, (times + s * WEEK) % (span * YEAR), low, high)
                for s in (-4, -3, -2, -1, 1, 2, 3, 4)
            ],
            axis=0,
        )
        entry: dict[str, object] = {"pairs": int(observed.sum())}
        for name, chance in (("chance_by_year", by_year), ("chance_by_week", by_week)):
            point = shares(observed, chance)
            boot = []
            for _ in range(2000):
                pick = rng.integers(0, len(observed), len(observed))
                boot.append(shares(observed[pick], chance[pick]))
            low_q, high_q = np.percentile(boot, [2.5, 97.5], axis=0)
            entry[name] = {
                "pairs_by_chance": round(float(chance.sum()), 1),
                "share_by_distance": [round(float(x), 3) for x in point],
                "low": [round(float(x), 3) for x in low_q],
                "high": [round(float(x), 3) for x in high_q],
            }
        result[window] = entry
    OUT.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
