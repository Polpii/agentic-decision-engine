"""Do real cascades contain what a simulator built on the map leaves out?

Reads the public outage records of the Bonneville Power Administration, one page per year:
https://transmission.bpa.gov/Business/Operations/Outages/OutagesCY2012.htm and so on. They are not
copied into this repository.

A map-based simulator lets a failure travel between lines that meet at a substation. This script
counts how often automatic outages of lines come close together in time, and whether these lines
meet. Chance is removed by comparing with the same outages moved to other years, at the same time
of the year, which keeps the seasons.

Usage: python research/real_outages.py FOLDER_WITH_PAGES
"""

from __future__ import annotations

import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SAME_EVENT, SAME_CASCADE = 1.0, 60.0  # minutes, as in Dobson (2012)
YEAR = 365.25 * 24 * 60
OUT = Path(__file__).parents[1] / "results" / "wrong-simulator" / "real-outages.json"


def cells(page: str) -> list[list[str]]:
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S | re.I)
    return [
        [
            " ".join(html.unescape(re.sub(r"<[^>]+>", "", c)).split())
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)
        ]
        for row in rows
    ]


def parse(name: str) -> tuple[str, frozenset[str]] | None:
    """The line, and the substations in its name, which looks like one of

    * Olympia-Shelton No 4 230kV line
    * Libby-Libby FEC section of Libby-Bonners Ferry No 1 115kV line
    * Acord tap to Grandview-Red Mountain No 1 115kV line
    """
    match = re.match(
        r"^(?:(.+?) (section of|tap to) )?(.+?-.+?) ((?:Pole )?(?:No [\d&,]+ )?[\d.]+kV) lines?$",
        name,
    )
    if not match:
        return None
    part, _, route, number = match.groups()
    line, places = f"{route} {number}", [*route.split("-"), *(part or "").split("-")]
    return line, frozenset(p.strip().lower() for p in places if p.strip())


def load(folder: Path) -> tuple[np.ndarray, list[str], dict[str, frozenset[str]], int]:
    """Times in minutes and lines of automatic outages, substations per line, names not read."""
    found: dict[str, tuple[float, str]] = {}
    places: dict[str, frozenset[str]] = {}
    unread = 0
    for path in sorted(folder.glob("*.htm")):
        for row in cells(path.read_text("utf-8", errors="replace")):
            if len(row) < 13 or row[8] != "Auto":
                continue  # 11 or 12 cells: a feeder to one customer, not a line of the network
            read = parse(row[2])
            if read is None:
                unread += 1
                continue
            line, ends = read
            places[line] = places.get(line, frozenset()) | ends
            when = datetime.strptime(row[0], "%m/%d/%Y %H:%M")
            minutes = (when - datetime(1999, 1, 1)).total_seconds() / 60
            found[row[-1]] = (minutes, line)
    ordered = sorted(found.values())
    return np.array([t for t, _ in ordered]), [line for _, line in ordered], places, unread


def pairs(times: np.ndarray, others: np.ndarray, low: float, high: float) -> np.ndarray:
    """Index pairs where ``others`` follows ``times`` by more than ``low``, at most ``high``."""
    first = np.searchsorted(others, times + low, "right")
    last = np.searchsorted(others, times + high, "right")
    return np.array([(i, j) for i in range(len(times)) for j in range(first[i], last[i])], int)


def compare(
    times: np.ndarray, lines: list[str], places: dict[str, frozenset[str]]
) -> dict[str, dict[str, float]]:
    """Pairs of outages of different lines, and how many remain once chance is removed."""
    span = int((times[-1] + 1) // YEAR)

    def count(shift: int, low: float, high: float) -> tuple[int, int]:
        moved = times if not shift else (times + shift * YEAR) % (span * YEAR)
        order = np.argsort(moved, kind="stable")
        total = meeting = 0
        for i, k in pairs(times, moved[order], low, high):
            one, two = lines[i], lines[order[k]]
            if one != two:
                total += 1
                meeting += bool(places[one] & places[two])
        return total, meeting

    result = {}
    for name, low, high in (
        ("together", -1e-6, SAME_EVENT),
        ("following", SAME_EVENT, SAME_CASCADE),
    ):
        total, meeting = count(0, low, high)
        chance = np.array([count(s, low, high) for s in range(1, span, 3)], float)
        by_chance, meeting_by_chance = chance.mean(axis=0)
        linked = meeting - meeting_by_chance
        apart = total - by_chance - linked
        result[name] = {
            "pairs": total,
            "pairs_that_meet": meeting,
            "pairs_by_chance": round(float(by_chance), 1),
            "share_off_the_map": round(float(apart / (apart + linked)), 3),
        }
    return result


def main(folder: Path) -> None:
    times, lines, places, unread = load(folder)
    names = np.array(lines)
    inside = times >= 0  # pages also repeat lines that were already out when their year began
    times, names = times[inside], names[inside]
    day = (times // (24 * 60)).astype(int)
    _, where, size = np.unique(day, return_inverse=True, return_counts=True)
    calm = size[where] <= np.quantile(size, 0.99)  # without the 1% of days with most outages
    result = {
        "outages": len(times),
        "names_not_read": unread,
        "lines": len(set(names)),
        "all_days": compare(times, list(names), places),
        "outages_without_busiest_days": int(calm.sum()),
        "without_busiest_days": compare(times[calm], list(names[calm]), places),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
