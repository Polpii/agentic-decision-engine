from __future__ import annotations

import os

# Threads instead of processes: they start at once. test_recovery.py covers the processes.
os.environ.setdefault("ADIE_WORKERS", "0")

import numpy as np
import pytest

from adie.core import Edge, Node, SystemGraph
from adie.runtime.mission import Mission, MissionConfig


@pytest.fixture
def chain() -> SystemGraph:
    """a -> b -> c, where c is the critical node."""
    return SystemGraph(
        name="chain",
        domain="custom",
        nodes=[
            Node(id="a", name="A", kind="x", criticality=0.2, hazard=0, recovery=0),
            Node(id="b", name="B", kind="x", criticality=0.4, hazard=0, recovery=0),
            Node(id="c", name="C", kind="y", criticality=1.0, hazard=0, recovery=0,
                 tags=["protected"]),
        ],
        edges=[
            Edge(source="a", target="b", propagation=0.5, dependency=0.5),
            Edge(source="b", target="c", propagation=0.5, dependency=0.5),
        ],
    )  # fmt: skip


@pytest.fixture
def mission_factory():
    def make(**overrides: object) -> Mission:
        base = {"size": 20, "steps": 12, "epoch_len": 6, "seed": 3, "strategy": "noop"}
        return Mission(MissionConfig(**{**base, **overrides}))

    return make


@pytest.fixture
def context(mission_factory):
    """A decision context in the middle of a cascade."""
    mission = mission_factory(steps=18, size=24)
    mission.context = mission.build_context()
    mission.execute([])
    mission.context = mission.build_context()
    assert np.isfinite(mission.context.belief).all()
    return mission.context
