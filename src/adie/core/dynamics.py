"""One-step cascade dynamics, shared by the hidden world and the planners' simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adie.core.interventions import Effects
from adie.core.model import F32, CompiledSystem

BUFFER_REFILL = F32(0.25)


@dataclass
class State:
    failed: np.ndarray  # 0/1, shape (..., n)
    service: np.ndarray  # 0..1
    buffer: np.ndarray  # remaining autonomy in steps

    @classmethod
    def initial(cls, system: CompiledSystem, failed: np.ndarray) -> State:
        failed = failed.astype(F32)
        service = 1 - failed * (1 - system.failed_service)
        return cls(failed, service, np.broadcast_to(system.buffer, failed.shape).copy())


def failure_probability(
    system: CompiledSystem,
    failed: np.ndarray,
    effects: Effects,
    *,
    edge_hazard: np.ndarray | None = None,
    hazard_scale: float | np.ndarray = 1.0,
    edge_scale: float | np.ndarray = 1.0,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Probability that each healthy node fails during the next step.

    ``extra`` is hazard from causes that are not on the map, see :mod:`adie.core.mechanism`.
    """
    edges = system.edge_hazard if edge_hazard is None else edge_hazard
    pressure = np.matmul(failed * effects.flow, edges) * effects.flow * F32(edge_scale)
    inside = system.hazard * F32(hazard_scale) + pressure
    if extra is not None:
        inside = inside + extra
    total = inside * system.vulnerability * effects.hazard
    if system.load_coupling:
        total = total * (1 + F32(system.load_coupling) * np.matmul(failed, system.peers))
    return -np.expm1(-total)


def step(
    system: CompiledSystem,
    state: State,
    effects: Effects,
    uniforms: np.ndarray,
    *,
    edge_hazard: np.ndarray | None = None,
    hazard_scale: float | np.ndarray = 1.0,
    edge_scale: float | np.ndarray = 1.0,
    extra: np.ndarray | None = None,
) -> State:
    """Advance one step.

    A single uniform per node drives both failure and recovery, because a node can only
    undergo one of the two in a step. Reusing uniforms across plans gives common random
    numbers, which makes plan comparisons far less noisy.
    """
    p_fail = failure_probability(
        system,
        state.failed,
        effects,
        edge_hazard=edge_hazard,
        hazard_scale=hazard_scale,
        edge_scale=edge_scale,
        extra=extra,
    )
    p_recover = np.minimum(system.recovery + effects.recovery, F32(0.95))
    failed = np.where(state.failed > 0, uniforms >= p_recover, uniforms < p_fail).astype(F32)

    # Dependents react to the service delivered during the previous step.
    deficit = np.minimum(np.matmul(1 - state.service, system.dependency), 1) * effects.dependency
    covered = np.minimum(deficit, state.buffer)
    refill = np.where(deficit < 0.02, BUFFER_REFILL, F32(0))
    buffer = np.minimum(state.buffer - covered + refill, system.buffer)
    own = 1 - failed * (1 - system.failed_service)
    service = own * (1 - (deficit - covered)) * effects.service
    return State(failed, service.astype(F32), buffer.astype(F32))
