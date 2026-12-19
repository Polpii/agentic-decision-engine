"""The single loss used by planners, by the realised evaluation and by experiments."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ObjectiveWeights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    risk: float = Field(default=0.5, ge=0, description="Weight of failed criticality share.")
    service: float = Field(default=0.5, ge=0, description="Weight of lost service.")
    cost: float = Field(default=0.15, ge=0, description="Weight of budget share spent.")
    tail: float = Field(default=0.25, ge=0, le=1, description="Weight of CVaR90 vs mean.")


def cvar(values: np.ndarray, level: float = 0.9) -> float:
    """Mean of the worst ``1 - level`` share of ``values``."""
    k = max(1, int(np.ceil(len(values) * (1 - level) - 1e-9)))
    return float(np.sort(values)[-k:].mean())
