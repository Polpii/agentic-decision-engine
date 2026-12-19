"""All strategies by key, in display order."""

from __future__ import annotations

from adie.agents.providers import get_reasoner
from adie.strategies.agentic import Hybrid, LlmOnly, MultiAgent, SingleAgent
from adie.strategies.base import Strategy
from adie.strategies.classical import (
    Clairvoyant,
    CrossEntropy,
    GreedyMonteCarlo,
    MixedInteger,
    NoOp,
    RuleBased,
)

CLASSICAL = {
    c.key: c for c in (NoOp, RuleBased, GreedyMonteCarlo, MixedInteger, CrossEntropy, Clairvoyant)
}
AGENTIC = {c.key: c for c in (LlmOnly, SingleAgent, MultiAgent, Hybrid)}
STRATEGIES = {**CLASSICAL, **AGENTIC}


def build_strategy(key: str, reasoner: str) -> Strategy:
    if key in CLASSICAL:
        return CLASSICAL[key]()
    if key in AGENTIC:
        return AGENTIC[key](get_reasoner(reasoner))
    raise ValueError(f"unknown strategy {key!r}, expected one of {sorted(STRATEGIES)}")


def catalogue() -> list[dict[str, str]]:
    return [
        {"key": c.key, "title": c.title, "family": c.family, "summary": c.summary}
        for c in STRATEGIES.values()
    ]
