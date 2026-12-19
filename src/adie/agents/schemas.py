"""Structured outputs. Agents finish by calling a tool whose arguments follow these schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from adie.core.interventions import Action


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Hotspot(_Output):
    node: str = Field(description="Exact node id.")
    severity: Literal["high", "medium", "low"]
    reason: str = Field(max_length=400, description="Why it matters, citing tool results.")


class RiskAssessment(_Output):
    """Where the risk is and what is not known."""

    hotspots: list[Hotspot] = Field(max_length=12)
    information_gaps: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Ids of nodes whose true state is unclear and worth inspecting.",
    )
    summary: str = Field(max_length=800)


class CandidatePlan(_Output):
    actions: list[Action] = Field(max_length=20)


class SimulationReport(_Output):
    """Candidate plans that were simulated, best first."""

    candidates: list[CandidatePlan] = Field(max_length=6)
    summary: str = Field(max_length=800)


class PlanProposal(_Output):
    """The plan to execute. An empty list of actions means waiting."""

    actions: list[Action] = Field(max_length=20)
    rationale: str = Field(max_length=1200, description="Explanation for the human operator.")
