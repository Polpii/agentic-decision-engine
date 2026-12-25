"""Past incidents of one system, and what can be learned from them without a language model.

A learner sees the true timeline of twenty incidents and fits the hazards its simulator is missing.
Hazards add up, so each failure is shared between its possible causes in proportion to their hazard
(expectation-maximisation for a Poisson model with a failure observed as "at least one event").
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from adie.core.interventions import Action, ActionType
from adie.core.mechanism import Mechanism
from adie.core.model import F32, CompiledSystem, SystemGraph
from adie.core.rng import stream
from adie.core.world import World
from adie.environments import ENVIRONMENTS
from adie.runtime.mission import MissionConfig

INCIDENTS = 20
LINK_PENALTY = 6.0  # steps of exposure without failure that every unmapped link starts with
LINK_FLOOR = 0.03  # weaker links are noise
RATE_PRIOR = 4.0  # failures worth of belief in the mapped rates
PAIR_THRESHOLD = 3.5  # standard deviations of joint failures
MIN_GAIN = 3.0  # held-out log-likelihood that an extra cause must add


@dataclass(frozen=True)
class Incidents:
    """Arrays are (incident, step, node)."""

    before: np.ndarray  # failed at the start of the step
    after: np.ndarray  # failed at its end
    isolated: np.ndarray
    restored: np.ndarray
    known: np.ndarray  # failures that the review explains, such as a faulty deployment

    def part(self, keep: np.ndarray) -> Incidents:
        return Incidents(*(x[keep] for x in vars(self).values()))

    @property
    def watched(self) -> np.ndarray:
        """Nodes that could fail during the step for an unexplained reason."""
        return (self.before == 0) & ~self.known


def past_incidents(
    config: MissionConfig,
    truth: Mechanism,
    count: int = INCIDENTS,
    act: bool = True,
    policy: str = "random",
) -> Incidents:
    """Earlier incidents on the same system, with other luck and simple manual reactions.

    Each epoch the operators isolate two failed nodes and restore two others. With ``policy``
    "random" both are drawn at random; with "targeted" they isolate the failed nodes with the most
    working neighbours, as one would to contain a spread, and restore two of the rest at random.
    With "reactive" they isolate the two working nodes with the most failed neighbours, as one
    would before an expected failure, and restore two failed nodes at random.
    """
    env, scenario = ENVIRONMENTS[config.environment], config.scenario()
    custom = config.graph is not None  # a system described by someone else: any part may fail first
    entry = [n.id for n in scenario.graph.nodes if custom or n.kind in env.entry_kinds]
    shape = (count, config.steps, len(scenario.graph.nodes))
    out = Incidents(*(np.zeros(shape, t) for t in (np.int8, np.int8, bool, bool, bool)))
    for k in range(count):
        rng = stream(config.seed, "incident", k)
        start = rng.choice(len(entry), len(scenario.initial_failures), replace=False)
        world = World(
            scenario.graph,
            initial_failures=[entry[i] for i in start],
            shocks=[
                s.model_copy(update={"step": int(rng.integers(config.steps))})
                for s in scenario.shocks
            ],
            steps=config.steps,
            epoch_len=config.epoch_len,
            uncertainty=config.uncertainty,
            seed=config.seed * 1000 + 500 + k,
            mechanism=truth,
        )
        ids = world.system.ids
        for t in range(config.steps):
            if act and t % config.epoch_len == 0:
                down = rng.permutation(np.flatnonzero(world.state.failed))
                if policy == "targeted":
                    working = neighbours(world.system) @ (1 - world.state.failed.astype(F32))
                    first = down[np.argsort(-working[down], kind="stable")][:2]
                    down = np.concatenate([first, [i for i in down if i not in first]]).astype(int)
                kinds = [ActionType.ISOLATE] * 2 + [ActionType.RESTORE] * 2
                if policy == "reactive":
                    up = np.flatnonzero(world.state.failed == 0)
                    pressure = neighbours(world.system) @ world.state.failed.astype(F32)
                    threatened = [
                        i for i in up[np.argsort(-pressure[up], kind="stable")] if pressure[i] > 0
                    ]
                    chosen = [(ActionType.ISOLATE, i) for i in threatened[:2]]
                    chosen += [(ActionType.RESTORE, i) for i in down[:2]]
                else:
                    chosen = list(zip(kinds, down, strict=False))
                world.intervene([Action(type=a, target=ids[i]) for a, i in chosen])
            out.before[k, t] = world.state.failed
            effects = world.current_effects()
            out.isolated[k, t] = effects.flow < 1
            out.restored[k, t] = effects.recovery > 0
            for shock in world.advance():
                out.known[k, t, [world.system.index[x] for x in shock.targets]] = True
            out.after[k, t] = world.state.failed
    return out


class Fit:
    """Hazard of every watched node and step, as a sum of causes."""

    def __init__(self, system: CompiledSystem, data: Incidents) -> None:
        self.system, self.data = system, data
        self.watched = data.watched
        self.failed = (data.after == 1) & self.watched
        flow = np.where(data.isolated, 0.05, 1.0)
        self.source = data.before * flow
        self.flow = flow
        load = 1 + system.load_coupling * (data.before @ system.peers)
        self.scale = system.vulnerability * load  # multiplies every cause
        self.mapped = (system.hazard + (self.source @ system.edge_hazard) * flow) * self.scale

    def share(self, hazard: np.ndarray) -> np.ndarray:
        """Expected events behind each failure, divided by its hazard."""
        h = np.maximum(hazard, 1e-9)
        return np.where(self.failed, 1 / -np.expm1(-h), 0.0)

    def unmapped(self, m: Mechanism) -> np.ndarray:
        """Hazard of unmapped links and rebounds, without strikes."""
        rebound = self.data.isolated.astype(float) @ m.rebound
        strain = self.data.restored.astype(float) @ m.strain
        return ((self.source @ m.links) * self.flow + rebound + strain) * self.scale

    def log_likelihood(self, rates: np.ndarray, m: Mechanism) -> float:
        base = self.mapped * rates + self.unmapped(m)
        quiet = self._log(base)
        total = quiet.sum()
        for g in range(m.groups):
            inside = m.members[g] > 0
            struck = self._log(base + m.impact[g] * self.scale)[..., inside].sum(axis=-1)
            calm = quiet[..., inside].sum(axis=-1)
            rate = np.clip(m.rate[g], 1e-9, 1 - 1e-9)
            total += (np.logaddexp(np.log(rate) + struck, np.log1p(-rate) + calm) - calm).sum()
        return float(total)

    def _log(self, hazard: np.ndarray) -> np.ndarray:
        h = np.maximum(hazard, 1e-9)
        return np.where(self.failed, np.log(-np.expm1(-h)), np.where(self.watched, -h, 0.0))

    def rates(self, m: Mechanism, rounds: int = 30) -> np.ndarray:
        """Correction of the mapped hazards of each node, pulled towards 1."""
        r = np.ones(self.system.n)
        extra = self.unmapped(m) + self._strike_hazard(m)
        exposure = np.where(self.watched, self.mapped, 0).sum(axis=(0, 1))
        for _ in range(rounds):
            events = (self.share(self.mapped * r + extra) * self.mapped * r).sum(axis=(0, 1))
            r = (events + RATE_PRIOR) / (exposure + RATE_PRIOR)
        return r

    def _strike_hazard(self, m: Mechanism) -> np.ndarray:
        if not m.groups:
            return np.zeros_like(self.mapped)
        out = np.zeros_like(self.mapped)
        for g in range(m.groups):
            inside = m.members[g] > 0
            quiet = self._log(self.mapped)[..., inside].sum(axis=-1)
            struck = self._log(self.mapped + m.impact[g] * self.scale)[..., inside].sum(axis=-1)
            odds = np.log(m.rate[g]) - np.log1p(-m.rate[g]) + struck - quiet
            out += (1 / (1 + np.exp(-odds)))[..., None] * m.impact[g] * m.members[g]
        return out * self.scale


def calibrated(fit: Fit, mechanism: Mechanism) -> CompiledSystem:
    """The map with the fitted rate of each node."""
    rates = fit.rates(mechanism).astype(F32)
    s = fit.system
    return replace(s, hazard=s.hazard * rates, edge_hazard=s.edge_hazard * rates)


def learn_links(fit: Fit, rounds: int = 60) -> Mechanism:
    n, none = fit.system.n, Mechanism.none(fit.system.n)
    allowed = (fit.system.edge_hazard == 0) & ~np.eye(n, dtype=bool)
    reach = np.where(fit.watched, fit.scale * fit.flow, 0)
    exposure = np.einsum("kti,ktj->ij", fit.source, reach) + LINK_PENALTY
    w = np.where(allowed, 0.02, 0.0)
    for _ in range(rounds):
        total = fit.mapped + (fit.source @ w) * fit.flow * fit.scale
        pull = fit.share(total) * fit.flow * fit.scale
        w = w * np.einsum("kti,ktj->ij", fit.source, pull) / exposure
    return replace(none, links=np.where(w > LINK_FLOOR, w, 0).astype(F32))


def learn_groups(fit: Fit, rounds: int = 30) -> Mechanism:
    none = Mechanism.none(fit.system.n)
    p = np.where(fit.watched, -np.expm1(-fit.mapped), 0)
    surprise = (fit.failed - p).reshape(-1, fit.system.n)
    variance = (p * (1 - p)).reshape(-1, fit.system.n) + 1e-6
    together = surprise.T @ surprise / np.sqrt(variance.T @ variance)
    joint = fit.failed.reshape(-1, fit.system.n).astype(float)
    linked = (together > PAIR_THRESHOLD) & (joint.T @ joint >= 2)
    np.fill_diagonal(linked, False)
    groups: list[np.ndarray] = []
    left = linked.copy()
    while left.any():
        i, j = np.unravel_index(np.argmax(np.where(left, together, -np.inf)), left.shape)
        group = [int(i), int(j)]
        while True:
            support = linked[group].mean(axis=0)
            support[group] = 0
            best = int(np.argmax(support))
            if support[best] < 0.6:
                break
            group.append(best)
        left[group], left[:, group] = False, False
        if len(group) >= 3:
            groups.append(np.isin(np.arange(fit.system.n), group).astype(F32))
    if not groups:
        return none
    steps = fit.mapped.shape[0] * fit.mapped.shape[1]
    rate, impact = [], []
    for member in groups:
        inside = member > 0
        quiet = fit._log(fit.mapped)[..., inside].sum(axis=-1)
        best_score, best_pair = -np.inf, (0.01, 1.0)
        for h in (0.3, 0.6, 1.0, 1.5, 2.2, 3.0):
            struck = fit._log(fit.mapped + h * fit.scale)[..., inside].sum(axis=-1)
            r = 0.03
            for _ in range(rounds):
                odds = np.log(r) - np.log1p(-r) + struck - quiet
                r = ((1 / (1 + np.exp(-odds))).sum() + 0.5) / (steps + 10)
            score = np.logaddexp(np.log(r) + struck, np.log1p(-r) + quiet).sum()
            if score > best_score:
                best_score, best_pair = score, (r, h)
        rate.append(best_pair[0])
        impact.append(best_pair[1])
    return replace(
        none, members=np.stack(groups), rate=np.array(rate, F32), impact=np.array(impact, F32)
    )


def neighbours(system: CompiledSystem) -> np.ndarray:
    linked = (system.edge_hazard > 0) | (system.dependency > 0)
    return (linked | linked.T).astype(F32)


def learn_rebound(fit: Fit, rounds: int = 60) -> Mechanism:
    near = neighbours(fit.system)
    reached = (fit.data.isolated.astype(float) @ near) * fit.scale
    exposure = np.where(fit.watched, reached, 0).sum() + 5.0
    c = 0.05
    for _ in range(rounds):
        c = c * (fit.share(fit.mapped + c * reached) * reached).sum() / exposure
    return replace(Mechanism.none(fit.system.n), rebound=(c * near).astype(F32))


FAMILIES = {"storm": learn_groups, "remote": learn_links, "rebound": learn_rebound}


def learn(system: CompiledSystem, data: Incidents, families: list[str]) -> tuple[str, Mechanism]:
    """The family that best predicts held-out incidents, refitted on all of them, or none."""
    half = np.arange(len(data.before)) % 2 == 0
    folds = [(data.part(half), data.part(~half)), (data.part(~half), data.part(half))]
    none = Mechanism.none(system.n)

    def held_out(family: str | None) -> float:
        total = 0.0
        for train, test in folds:
            fit = Fit(system, train)
            m = FAMILIES[family](fit) if family else none
            total += Fit(system, test).log_likelihood(fit.rates(m), m)
        return total

    reference = held_out(None)
    gains = {f: held_out(f) - reference for f in families}
    best = max(gains, key=lambda f: gains[f])
    if gains[best] < MIN_GAIN:
        return "none", none
    return best, FAMILIES[best](Fit(system, data))


#: What a node does, and the part of a mechanism that carries its effect on others.
TRIGGERS = {"failed": "links", "isolated": "rebound", "restored": "strain"}


def relations(system: CompiledSystem, graph: SystemGraph) -> dict[str, np.ndarray]:
    feeds = ((system.edge_hazard > 0) | (system.dependency > 0)).astype(float)
    out = {
        "itself": np.eye(system.n),
        "what it feeds": feeds,
        "what feeds it": feeds.T,
        "any neighbour": neighbours(system).astype(float),
        "everyone": 1 - np.eye(system.n),
    }
    for name in ("kind", "layer", "group"):
        values = [getattr(node, name) for node in graph.nodes]
        same = [[a is not None and a == b for b in values] for a in values]
        out[f"same {name}"] = np.array(same, float) * (1 - np.eye(system.n))
    return out


def language(system: CompiledSystem, graph: SystemGraph) -> dict[str, tuple[str, np.ndarray]]:
    """Every cause of the language: the trigger, and who feels it."""
    kinds = [node.kind for node in graph.nodes]
    targets = {"any node": np.ones(system.n)} | {
        f"a {k}": np.array([float(x == k) for x in kinds]) for k in dict.fromkeys(kinds)
    }
    return {
        f"{trigger} -> {relation} -> {target}": (trigger, matrix * mask)
        for trigger in TRIGGERS
        for relation, matrix in relations(system, graph).items()
        for target, mask in targets.items()
        if not (trigger == "failed" and relation == "itself")  # a failed node cannot fail
        if (matrix * mask).any()
    }


def learn_sentence(fit: Fit, trigger: str, matrix: np.ndarray, rounds: int = 25) -> Mechanism:
    """One strength for one cause of the language."""
    if trigger == "failed":
        reached = (fit.source @ matrix) * fit.flow * fit.scale
    else:
        reached = (getattr(fit.data, trigger).astype(float) @ matrix) * fit.scale
    exposure = np.where(fit.watched, reached, 0).sum() + 5.0
    c = 0.05
    for _ in range(rounds):
        c = c * (fit.share(fit.mapped + c * reached) * reached).sum() / exposure
    none = Mechanism.none(fit.system.n)
    return replace(none, **{TRIGGERS[trigger]: (c * matrix).astype(F32)})


def scores(
    system: CompiledSystem,
    graph: SystemGraph,
    data: Incidents,
    families: list[str],
    exclude: Callable[[str], bool] | None = None,
) -> tuple[dict[str, float], dict[str, Callable[[Fit], Mechanism]]]:
    """Held-out log-likelihood gain over no cause of every cause of the language and of
    ``families``, and how to fit each one."""
    half = np.arange(len(data.before)) % 2 == 0
    folds = [(data.part(half), data.part(~half)), (data.part(~half), data.part(half))]
    fits = [(Fit(system, train), Fit(system, test)) for train, test in folds]
    none = Mechanism.none(system.n)
    sentences = language(system, graph)
    makers: dict[str, Callable[[Fit], Mechanism]] = {f: FAMILIES[f] for f in families}
    for name, (trigger, matrix) in sentences.items():
        if exclude is not None and exclude(name):
            continue
        makers[name] = partial(learn_sentence, trigger=trigger, matrix=matrix)

    def held_out(make: Callable[[Fit], Mechanism] | None) -> float:
        total = 0.0
        for train, test in fits:
            m = make(train) if make else none
            total += test.log_likelihood(train.rates(m, rounds=12), m)
        return total

    reference = held_out(None)
    return {name: held_out(make) - reference for name, make in makers.items()}, makers


def search(
    system: CompiledSystem,
    graph: SystemGraph,
    data: Incidents,
    families: list[str],
    exclude: Callable[[str], bool] | None = None,
) -> tuple[str, Mechanism]:
    """The best of the language and of ``families``, or none. Same test as :func:`learn`.

    ``exclude`` removes the sentences whose name it accepts, to test a smaller language.
    """
    gains, makers = scores(system, graph, data, families, exclude)
    best = max(gains, key=lambda name: gains[name])
    if gains[best] < MIN_GAIN + np.log(len(makers)):  # many tries find something by luck
        return "none", Mechanism.none(system.n)
    return best, makers[best](Fit(system, data))
