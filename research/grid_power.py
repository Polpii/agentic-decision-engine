"""Electrical data of a grid of research/grids/ for research/power.py, from its MATPOWER case.

Reviews of the first power-flow study (research/grid_physics.py, research/physics.py) found that it
ignored transformer taps, counted synchronous condensers as generation, let units exceed their
maximum output and invented line ratings where the case has them. This file keeps, for the same
buses and lines:

- the susceptance of every line, 1 / (x * tap), parallel circuits added;
- the long-term rating (rateA) of every line, parallel circuits added, or 0 where the case has none;
- the output and the maximum output of the in-service units that produce in the case; units with
  no output in the case, such as synchronous condensers, are left out.

Usage: python research/grid_power.py CASE.m KEY
The case files come from github.com/MATPOWER/matpower, folder data/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from grid_import import TYPES, matrix

GRIDS = Path(__file__).parent / "grids"


def convert(text: str, key: str, source: str) -> dict[str, object]:
    topology = json.loads((GRIDS / f"{key}.json").read_text(encoding="utf-8"))
    known = {b["bus"] for b in topology["buses"]}
    lines: dict[tuple[int, int], list[float]] = {}
    for r in matrix(text, "branch"):
        a, b, x, rate, tap, status = int(r[0]), int(r[1]), r[3], r[5], r[8], int(r[10])
        if status and a != b and a in known and b in known:
            got = lines.setdefault((min(a, b), max(a, b)), [0.0, 0.0, 1.0])
            got[0] += 1 / (x * (tap or 1.0))
            got[1] += rate
            got[2] *= float(rate > 0)  # a rating is known only if every circuit has one
    if sorted(map(list, lines)) != sorted(topology["lines"]):
        raise ValueError("the lines differ from the topology file")
    units: dict[int, list[float]] = {}
    for r in matrix(text, "gen"):
        bus, pg, status, pmax = int(r[0]), r[1], int(r[7]), r[8]
        if status and bus in known and pg > 0:
            got = units.setdefault(bus, [0.0, 0.0])
            got[0] += pg
            got[1] += max(pmax, pg)
    demand = {int(r[0]): r[2] for r in matrix(text, "bus") if int(r[1]) in TYPES}
    return {
        "name": topology["name"],
        "source": source,
        "buses": [
            {"bus": b, "demand_mw": max(demand[b], 0.0), "output_mw": u[0], "capacity_mw": u[1]}
            for b in sorted(known)
            for u in [units.get(b, [0.0, 0.0])]
        ],
        "lines": [
            {
                "from": a,
                "to": b,
                "susceptance": round(s, 6),
                "rating_mw": round(rate, 3) if known_rate else 0.0,
            }
            for (a, b), (s, rate, known_rate) in lines.items()
        ],
    }


def main(path: str, key: str) -> None:
    case = Path(path).stem
    data = convert(
        Path(path).read_text(encoding="utf-8"),
        key,
        f"MATPOWER data/{case}.m (github.com/MATPOWER/matpower); susceptances with taps, "
        "rateA, output and maximum output of producing units, real demand",
    )
    out = GRIDS / "power"
    out.mkdir(exist_ok=True)
    (out / f"{key}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    buses, lines = data["buses"], data["lines"]
    load = sum(b["demand_mw"] for b in buses)  # type: ignore[union-attr]
    made = sum(b["output_mw"] for b in buses)  # type: ignore[union-attr]
    cap = sum(b["capacity_mw"] for b in buses)  # type: ignore[union-attr]
    rated = sum(ln["rating_mw"] > 0 for ln in lines)  # type: ignore[union-attr]
    print(
        f"{key}: {len(lines)} lines ({rated} rated), demand {load:.0f} MW, "  # type: ignore[arg-type]
        f"output {made:.0f} MW, capacity {cap:.0f} MW"
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
