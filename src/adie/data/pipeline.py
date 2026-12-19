"""ETL pipeline: raw rows in, validated :class:`SystemGraph` and quality report out.

Bad rows are quarantined with a reason instead of failing the load or disappearing silently,
and every default that was filled in is counted.
"""

from __future__ import annotations

import contextlib
import math
from collections import Counter
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from adie.core.model import Edge, Node, SystemGraph
from adie.data.connectors import Connector, RawTables, Row

ALIASES = {
    "node_id": "id", "asset_id": "id", "asset": "id", "label": "name", "type": "kind",
    "category": "kind", "importance": "criticality", "failure_rate": "hazard",
    "recovery_rate": "recovery", "inventory_steps": "buffer", "redundancy_group": "group",
    "from": "source", "src": "source", "upstream": "source", "to": "target", "dst": "target",
    "downstream": "target", "spread": "propagation", "weight": "dependency",
}  # fmt: skip
NODE_FIELDS = set(Node.model_fields)
EDGE_FIELDS = set(Edge.model_fields)
OPTIONAL_NODE = ("criticality", "hazard", "recovery", "vulnerability")


class Rejected(BaseModel):
    table: str
    row: int = Field(description="1-based position, header excluded.")
    reason: str


class QualityReport(BaseModel):
    source: str
    nodes_read: int
    nodes_loaded: int
    edges_read: int
    edges_loaded: int
    rejected: list[Rejected]
    defaults_filled: dict[str, int]
    ignored_columns: list[str]
    isolated_nodes: list[str]


class IngestResult(BaseModel):
    graph: SystemGraph
    report: QualityReport


def run_pipeline(
    connector: Connector, *, name: str = "Imported system", domain: str = "custom"
) -> IngestResult:
    raw = connector.extract()
    return transform(raw, name=name, domain=domain)


def transform(raw: RawTables, *, name: str, domain: str) -> IngestResult:
    rejected: list[Rejected] = []
    ignored: set[str] = set()
    defaults: Counter[str] = Counter()

    nodes: dict[str, Node] = {}
    for k, row in enumerate(raw.nodes, 1):
        clean = _normalise(row, NODE_FIELDS, ignored)
        clean.setdefault("name", str(clean.get("id", "")))
        clean.setdefault("kind", "node")
        missing = [f for f in OPTIONAL_NODE if f not in clean]
        try:
            node = Node(**clean)
        except ValidationError as exc:
            rejected.append(Rejected(table="nodes", row=k, reason=_reason(exc)))
            continue
        if node.id in nodes:
            rejected.append(Rejected(table="nodes", row=k, reason=f"duplicate id {node.id}"))
            continue
        defaults.update(missing)
        nodes[node.id] = node

    edges: dict[tuple[str, str], Edge] = {}
    for k, row in enumerate(raw.edges, 1):
        clean = _normalise(row, EDGE_FIELDS, ignored)
        try:
            edge = Edge(**clean)
        except ValidationError as exc:
            rejected.append(Rejected(table="edges", row=k, reason=_reason(exc)))
            continue
        unknown = [x for x in (edge.source, edge.target) if x not in nodes]
        pair = (edge.source, edge.target)
        if unknown:
            reason = f"unknown node {', '.join(unknown)}"
        elif edge.source == edge.target:
            reason = "link from a node to itself"
        elif pair in edges:
            reason = "duplicate link"
        elif edge.propagation == 0 and edge.dependency == 0:
            reason = "link has neither propagation nor dependency"
        else:
            edges[pair] = edge
            continue
        rejected.append(Rejected(table="edges", row=k, reason=reason))

    if len(nodes) < 2:
        details = "; ".join(f"row {r.row}: {r.reason}" for r in rejected[:5])
        raise ValueError(f"at least two valid nodes are required. {details}".strip())

    layered = _with_layers(nodes, edges, has_layers=any("layer" in r for r in raw.nodes))
    linked = {x for pair in edges for x in pair}
    graph = SystemGraph(
        name=name,
        domain=domain,
        nodes=layered,
        edges=list(edges.values()),
        metadata={"source": raw.source},
    )
    return IngestResult(
        graph=graph,
        report=QualityReport(
            source=raw.source,
            nodes_read=len(raw.nodes),
            nodes_loaded=len(nodes),
            edges_read=len(raw.edges),
            edges_loaded=len(edges),
            rejected=rejected,
            defaults_filled=dict(defaults),
            ignored_columns=sorted(ignored),
            isolated_nodes=[n for n in nodes if n not in linked],
        ),
    )


def _normalise(row: Row, fields: set[str], ignored: set[str]) -> dict[str, Any]:
    """Rename columns, trim text, read percentages and drop empty cells."""
    out: dict[str, Any] = {}
    for raw_key, value in row.items():
        key = str(raw_key or "").strip().lower().replace(" ", "_")
        key = key if key in fields else ALIASES.get(key, key)
        if key not in fields:
            ignored.add(str(raw_key))
            continue
        if isinstance(value, str):
            value = value.strip()
            if value.endswith("%"):
                with contextlib.suppress(ValueError):  # validation reports the original text
                    value = float(value[:-1].replace(",", ".")) / 100
        if value is None or value == "" or (isinstance(value, float) and math.isnan(value)):
            continue
        if key == "tags" and isinstance(value, str):
            value = [t.strip() for t in value.split("|") if t.strip()]
        elif key in ("id", "name", "source", "target"):
            value = str(value)
        out[key] = value
    return out


def _with_layers(
    nodes: dict[str, Node], edges: dict[tuple[str, str], Edge], *, has_layers: bool
) -> list[Node]:
    """Derive display layers from the dependency order when the source gives none."""
    if has_layers:
        return list(nodes.values())
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    condensed = nx.condensation(graph)  # cycles collapse into one component
    depth: dict[int, int] = {}
    for c in nx.topological_sort(condensed):
        depth[c] = max((depth[p] + 1 for p in condensed.predecessors(c)), default=0)
    member = condensed.graph["mapping"]
    return [n.model_copy(update={"layer": min(depth[member[i]], 20)}) for i, n in nodes.items()]


def _reason(exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(x) for x in first["loc"])
    return f"{where}: {first['msg']}"
