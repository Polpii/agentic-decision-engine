"""Causes of failure that are not on the map of a system.

Used to study planners whose simulator leaves something out. Missions never have one: the world
only gets a mechanism when a study gives it one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adie.core.interventions import Effects
from adie.core.model import F32


@dataclass(frozen=True)
class Mechanism:
    """Extra hazard per step. Like mapped hazards, it is reduced by hardening a node."""

    links: np.ndarray  # [source, target], hazard from a failed source, cut by isolation
    members: np.ndarray  # [group, node], 0/1
    rate: np.ndarray  # chance per step that each group is struck
    impact: np.ndarray  # hazard of the members of a struck group
    rebound: np.ndarray  # [isolated node, neighbour], hazard while the first is isolated
    strain: np.ndarray  # [node being restored, other node], hazard during the repair

    @classmethod
    def none(cls, n: int) -> Mechanism:
        square, empty = np.zeros((n, n), F32), np.zeros(0, F32)
        return cls(square, np.zeros((0, n), F32), empty, empty, square, square)

    @property
    def groups(self) -> int:
        return len(self.rate)

    def strikes(self, uniforms: np.ndarray) -> np.ndarray:
        return (uniforms < self.rate).astype(F32)

    def hazard(self, failed: np.ndarray, effects: Effects, strikes: np.ndarray) -> np.ndarray:
        """Extra hazard per node. ``strikes`` ends with the group axis, ``failed`` with nodes."""
        total = np.matmul(failed * effects.flow, self.links) * effects.flow
        if self.rebound.any():
            isolated = (effects.flow < 1).astype(F32)
            total = total + np.matmul(isolated, self.rebound)
        if self.strain.any():
            repaired = (effects.recovery > 0).astype(F32)
            total = total + np.matmul(repaired, self.strain)
        if self.groups:
            total = total + np.matmul(strikes * self.impact.astype(F32), self.members)
        return total.astype(F32)

    def served(self, failed: np.ndarray, effects: Effects) -> np.ndarray | None:
        """Share of its service that each node keeps for a cause outside the cascade, such as
        what a power grid can still deliver. None: the cause does not limit service."""
        return None

    def expected(self, belief: np.ndarray, effects: Effects) -> np.ndarray:
        """The hazard to use where only probabilities are known."""
        average = -np.log1p(-self.rate * -np.expm1(-self.impact)) / np.maximum(self.impact, 1e-9)
        return self.hazard(belief, effects, average.astype(F32))
