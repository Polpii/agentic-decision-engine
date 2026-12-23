"""Turn a MATPOWER case file into the grid format of research/grids/: topology, bus types and real
demand only.

Usage: python research/grid_import.py CASE.m NAME "Display name"
The case files come from github.com/MATPOWER/matpower, folder data/.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

GRIDS = Path(__file__).parent / "grids"
TYPES = {1: "load", 2: "generator", 3: "slack"}


def matrix(text: str, name: str) -> list[list[float]]:
    """The rows of ``mpc.NAME = [ ... ];``, comments removed."""
    found = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", text, re.S)
    if found is None:
        raise ValueError(f"no mpc.{name} in the file")
    rows = []
    for line in found.group(1).splitlines():
        line = line.split("%")[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(x) for x in line.split()])
    return rows


def convert(text: str, name: str, source: str) -> dict[str, object]:
    buses = [
        {"bus": int(r[0]), "type": TYPES[int(r[1])], "demand_mw": r[2]}
        for r in matrix(text, "bus")
        if int(r[1]) in TYPES  # type 4 is an isolated bus
    ]
    known = {b["bus"] for b in buses}
    lines: list[list[int]] = []
    for r in matrix(text, "branch"):
        a, b, status = int(r[0]), int(r[1]), int(r[10])
        pair = sorted((a, b))
        if status and a != b and a in known and b in known and pair not in lines:
            lines.append(pair)
    return {"name": name, "source": source, "buses": buses, "lines": lines}


def main(path: str, key: str, name: str) -> None:
    case = Path(path).stem
    data = convert(
        Path(path).read_text(encoding="utf-8"),
        name,
        f"MATPOWER data/{case}.m (github.com/MATPOWER/matpower); "
        "topology, bus types and real demand only",
    )
    (GRIDS / f"{key}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"{key}: {len(data['buses'])} buses, {len(data['lines'])} lines")  # type: ignore[arg-type]


if __name__ == "__main__":
    main(*sys.argv[1:4])
