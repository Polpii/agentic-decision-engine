"""Interchangeable simulated environments."""

from adie.environments.base import Environment, Scenario
from adie.environments.cybersecurity import CYBERSECURITY
from adie.environments.infrastructure import INFRASTRUCTURE
from adie.environments.supply_chain import SUPPLY_CHAIN

ENVIRONMENTS: dict[str, Environment] = {
    e.key: e for e in (CYBERSECURITY, SUPPLY_CHAIN, INFRASTRUCTURE)
}

__all__ = ["ENVIRONMENTS", "Environment", "Scenario"]
