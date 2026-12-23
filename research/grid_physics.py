"""Add the electrical data that a DC power flow needs to a grid of research/grids/.

The grids used by the earlier studies keep only topology, bus types and demand. This file keeps,
for the same buses and lines, the series reactance of every line (parallel circuits combined) and
the real output and capacity of the generators, so that research/physics.py can compute where
power flows after buses are lost or isolated.

Usage: python research/grid_physics.py CASE.m KEY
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
    susceptance: dict[tuple[int, int], float] = {}
    for r in matrix(text, "branch"):
        a, b, x, status = int(r[0]), int(r[1]), r[3], int(r[10])
        if status and a != b and a in known and b in known:
            pair = (min(a, b), max(a, b))
            susceptance[pair] = susceptance.get(pair, 0.0) + 1 / x
    lines = [list(p) for p in susceptance]
    if sorted(lines) != sorted(topology["lines"]):
        raise ValueError("the lines differ from the topology file")
    output: dict[int, list[float]] = {}
    for r in matrix(text, "gen"):
        bus, pg, status, pmax = int(r[0]), r[1], int(r[7]), r[8]
        if status and bus in known:
            got = output.setdefault(bus, [0.0, 0.0])
            got[0] += max(pg, 0.0)
            got[1] += max(pmax, pg, 0.0)
    demand = {int(r[0]): r[2] for r in matrix(text, "bus") if int(r[1]) in TYPES}
    return {
        "name": topology["name"],
        "source": source,
        "buses": [
            {"bus": b, "demand_mw": max(demand[b], 0.0), "output_mw": o[0], "capacity_mw": o[1]}
            for b in sorted(known)
            for o in [output.get(b, [0.0, 0.0])]
        ],
        "lines": [
            {"from": a, "to": b, "susceptance": round(s, 6)} for (a, b), s in susceptance.items()
        ],
    }


def main(path: str, key: str) -> None:
    case = Path(path).stem
    data = convert(
        Path(path).read_text(encoding="utf-8"),
        key,
        f"MATPOWER data/{case}.m (github.com/MATPOWER/matpower); line reactances, "
        "generator output and capacity, real demand",
    )
    out = GRIDS / "physics"
    out.mkdir(exist_ok=True)
    (out / f"{key}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    load = sum(b["demand_mw"] for b in data["buses"])  # type: ignore[union-attr]
    made = sum(b["output_mw"] for b in data["buses"])  # type: ignore[union-attr]
    print(f"{key}: {len(data['lines'])} lines, demand {load:.0f} MW, output {made:.0f} MW")  # type: ignore[arg-type]


if __name__ == "__main__":
    main(*sys.argv[1:3])
