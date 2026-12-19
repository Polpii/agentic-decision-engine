"""Interventions and how they modify the dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict

from adie.core.model import F32, CompiledSystem


class ActionType(StrEnum):
    ISOLATE = "isolate"
    HARDEN = "harden"
    RESTORE = "restore"
    BACKUP = "backup"
    INSPECT = "inspect"


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: ActionType
    target: str

    @property
    def key(self) -> str:
        return f"{self.type.value}:{self.target}"


BASE_COST: dict[ActionType, float] = {
    ActionType.ISOLATE: 2.0,
    ActionType.HARDEN: 3.0,
    ActionType.RESTORE: 4.0,
    ActionType.BACKUP: 3.0,
    ActionType.INSPECT: 0.5,
}

ISOLATION_LEAK = 0.05
ISOLATION_SERVICE = 0.35
HARDEN_FACTOR = 0.30
HARDEN_SERVICE = 0.75
HARDEN_DOWNTIME = 2
RESTORE_BOOST = 0.55
BACKUP_FACTOR = 0.35

DESCRIPTIONS: dict[ActionType, str] = {
    ActionType.ISOLATE: "Cut 95% of failure propagation in and out of the node until the next "
    "decision point. The node keeps only 35% of its service meanwhile.",
    ActionType.HARDEN: "Permanently reduce the node's failure hazard by 70%. "
    "Costs 25% of its service for two steps.",
    ActionType.RESTORE: "Send a recovery team: +55 points of per-step recovery probability "
    "until the next decision point.",
    ActionType.BACKUP: "Activate alternate supply: permanently cut the impact of upstream "
    "outages on the node by 65%.",
    ActionType.INSPECT: "Obtain exact, noise-free observations of the node until the next "
    "decision point. No direct effect on the system.",
}


def action_cost(system: CompiledSystem, action: Action) -> float:
    return BASE_COST[action.type] * float(system.cost_factor[system.index[action.target]])


def plan_cost(system: CompiledSystem, actions: Sequence[Action]) -> float:
    return round(sum(action_cost(system, a) for a in actions), 6)


def plan_key(actions: Sequence[Action]) -> tuple[str, ...]:
    return tuple(sorted(a.key for a in actions))


@dataclass
class Effects:
    """Multipliers applied by interventions; arrays broadcast against ``(..., n)``."""

    flow: np.ndarray
    hazard: np.ndarray
    recovery: np.ndarray
    dependency: np.ndarray
    service: np.ndarray

    def reshape(self, index: object) -> Effects:
        """Apply the same indexing expression to every array."""
        return Effects(*(x[index] for x in vars(self).values()))


@dataclass
class Persistent:
    """Permanent changes accumulated over an episode."""

    hazard: np.ndarray
    dependency: np.ndarray

    @classmethod
    def none(cls, n: int) -> Persistent:
        return cls(np.ones(n, F32), np.ones(n, F32))

    def apply(self, system: CompiledSystem, actions: Sequence[Action]) -> Persistent:
        hazard, dependency = self.hazard.copy(), self.dependency.copy()
        for a in actions:
            i = system.index[a.target]
            if a.type is ActionType.HARDEN:
                hazard[i] = HARDEN_FACTOR
            elif a.type is ActionType.BACKUP:
                dependency[i] = BACKUP_FACTOR
        return Persistent(hazard, dependency)


class PlanEffects:
    """Effects of a batch of plans as a function of time since the decision."""

    def __init__(
        self,
        system: CompiledSystem,
        plans: Sequence[Sequence[Action]],
        base: Persistent,
        epoch_len: int,
    ) -> None:
        shape = (len(plans), system.n)
        self._isolated = np.zeros(shape, bool)
        self._restored = np.zeros(shape, bool)
        self._hardened = np.zeros(shape, bool)
        after = [base.apply(system, plan) for plan in plans]
        self._hazard = np.stack([p.hazard for p in after])
        self._dependency = np.stack([p.dependency for p in after])
        masks = {
            ActionType.ISOLATE: self._isolated,
            ActionType.RESTORE: self._restored,
            ActionType.HARDEN: self._hardened,
        }
        for k, plan in enumerate(plans):
            for a in plan:
                if a.type in masks:
                    masks[a.type][k, system.index[a.target]] = True
        self._epoch_len = epoch_len
        self._cache: dict[tuple[bool, bool], Effects] = {}

    def at(self, t: int) -> Effects:
        phase = (t < self._epoch_len, t < HARDEN_DOWNTIME)
        if phase not in self._cache:
            in_epoch, downtime = phase
            isolated = self._isolated & in_epoch
            restored = self._restored & in_epoch
            hardening = self._hardened & downtime
            self._cache[phase] = Effects(
                flow=np.where(isolated, F32(ISOLATION_LEAK), F32(1)),
                hazard=self._hazard,
                recovery=np.where(restored, F32(RESTORE_BOOST), F32(0)),
                dependency=self._dependency,
                service=np.where(isolated, F32(ISOLATION_SERVICE), F32(1))
                * np.where(hardening, F32(HARDEN_SERVICE), F32(1)),
            )
        return self._cache[phase]
