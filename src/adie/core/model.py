"""Domain-agnostic description of an interconnected system.

A system is a directed graph. An edge ``source -> target`` carries two independent couplings:

* ``propagation``: per-step probability that a failed source makes the target fail.
* ``dependency``: share of the target's service that is lost while the source delivers nothing.

Keeping them separate lets one engine express malware (high propagation, low dependency),
supply chains (low propagation, high dependency) and infrastructure (both, plus load shifting).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Unit = Annotated[float, Field(ge=0.0, le=1.0)]
F32 = np.float32


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(max_length=120)
    kind: str = Field(max_length=64)
    layer: int = Field(default=0, ge=0, le=20)
    group: str | None = Field(default=None, description="Redundancy group sharing load.")
    tags: list[str] = Field(default_factory=list)
    criticality: Unit = 0.5
    hazard: Annotated[float, Field(ge=0, le=5)] = 0.005
    vulnerability: Annotated[float, Field(ge=0, le=5)] = 1.0
    recovery: Unit = 0.05
    failed_service: Unit = Field(default=0.0, description="Service still delivered when failed.")
    buffer: Annotated[float, Field(ge=0, le=100)] = Field(
        default=0.0, description="Steps of full upstream outage the node can absorb."
    )
    cost_factor: Annotated[float, Field(gt=0, le=20)] = 1.0


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    kind: str = "dependency"
    propagation: Annotated[float, Field(ge=0, lt=1)] = 0.0
    dependency: Unit = 0.0


class SystemGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    domain: str
    nodes: list[Node] = Field(min_length=2, max_length=400)
    edges: list[Edge] = Field(default_factory=list, max_length=20_000)
    load_coupling: Annotated[float, Field(ge=0, le=10)] = Field(
        default=0.0, description="Extra hazard on group peers when a member is down."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_references(self) -> SystemGraph:
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate node ids")
        known = set(ids)
        seen: set[tuple[str, str]] = set()
        for e in self.edges:
            if e.source not in known or e.target not in known:
                raise ValueError(f"edge {e.source}->{e.target} references an unknown node")
            if e.source == e.target:
                raise ValueError(f"self-loop on {e.source}")
            if (e.source, e.target) in seen:
                raise ValueError(f"duplicate edge {e.source}->{e.target}")
            seen.add((e.source, e.target))
        return self

    def compile(self) -> CompiledSystem:
        return CompiledSystem.from_graph(self)


@dataclass(frozen=True)
class CompiledSystem:
    """Dense array form of a :class:`SystemGraph`, used by the simulators."""

    ids: tuple[str, ...]
    index: dict[str, int]
    weight: np.ndarray  # criticality normalised to sum to 1
    criticality: np.ndarray
    hazard: np.ndarray
    vulnerability: np.ndarray
    recovery: np.ndarray
    failed_service: np.ndarray
    buffer: np.ndarray
    cost_factor: np.ndarray
    edge_hazard: np.ndarray  # [source, target], -log(1 - propagation)
    dependency: np.ndarray  # [source, target], column sums capped at 0.95
    peers: np.ndarray  # [member, peer], share of the peer's group
    load_coupling: float

    @property
    def n(self) -> int:
        return len(self.ids)

    @classmethod
    def from_graph(cls, g: SystemGraph) -> CompiledSystem:
        n = len(g.nodes)
        index = {node.id: i for i, node in enumerate(g.nodes)}
        hazard = np.zeros((n, n), F32)
        dep = np.zeros((n, n), F32)
        for e in g.edges:
            i, j = index[e.source], index[e.target]
            hazard[i, j] = -np.log1p(-e.propagation)
            dep[i, j] = e.dependency
        column = dep.sum(axis=0)
        dep *= np.where(column > 0.95, 0.95 / np.maximum(column, 1e-9), 1.0).astype(F32)

        peers = np.zeros((n, n), F32)
        groups: dict[str, list[int]] = {}
        for i, node in enumerate(g.nodes):
            if node.group:
                groups.setdefault(node.group, []).append(i)
        for members in groups.values():
            if len(members) > 1:
                for i in members:
                    for j in members:
                        if i != j:
                            peers[i, j] = 1.0 / (len(members) - 1)

        def column_of(attr: str) -> np.ndarray:
            return np.array([getattr(node, attr) for node in g.nodes], F32)

        crit = column_of("criticality")
        return cls(
            ids=tuple(index),
            index=index,
            weight=(crit / max(float(crit.sum()), 1e-9)).astype(F32),
            criticality=crit,
            hazard=column_of("hazard"),
            vulnerability=column_of("vulnerability"),
            recovery=column_of("recovery"),
            failed_service=column_of("failed_service"),
            buffer=column_of("buffer"),
            cost_factor=column_of("cost_factor"),
            edge_hazard=hazard,
            dependency=dep,
            peers=peers,
            load_coupling=g.load_coupling,
        )
