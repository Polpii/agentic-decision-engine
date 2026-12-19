"""Closed-loop missions: a strategy repeatedly observes, decides and acts on a hidden world.

The mission itself is a LangGraph graph. Every strategy, classical or agentic, goes through the
same policy gate and the same human approval step, so comparisons are fair and no strategy can
reach the world without passing both.

    observe -> decide -> gate -> (approve) -> execute -> observe ... -> finish
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, TypedDict

import numpy as np
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from adie.core.interventions import BASE_COST, Action, ActionType
from adie.core.model import SystemGraph
from adie.core.montecarlo import PlanSimulator
from adie.core.objective import ObjectiveWeights
from adie.core.world import BeliefFilter, World, estimated_system
from adie.environments import ENVIRONMENTS, Scenario
from adie.observability import metrics
from adie.policy.engine import Constraints, PolicyEngine, Verdict
from adie.strategies.base import Decision, DecisionContext, Usage
from adie.strategies.registry import STRATEGIES, build_strategy

MAX_SIZE = 80


class MissionConfig(BaseModel):
    """Everything that determines a mission. Same configuration, same result."""

    model_config = ConfigDict(extra="forbid")

    environment: str = "cybersecurity"
    size: int = Field(default=32, ge=14, le=MAX_SIZE)
    seed: int = Field(default=7, ge=0, le=2**31 - 1)
    uncertainty: float = Field(default=0.4, ge=0, le=1)
    steps: int = Field(default=24, ge=4, le=96)
    epoch_len: int = Field(default=6, ge=1, le=24, description="Steps between decisions.")
    strategy: str = "hybrid"
    reasoner: str = "surrogate"
    constraints: Constraints = Field(default_factory=Constraints)
    weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)
    auto_approve: bool = Field(
        default=False, description="Simulate an approver who accepts every request."
    )
    graph: SystemGraph | None = Field(default=None, description="Custom system to use instead.")
    initial_failures: list[str] = Field(default_factory=list, description="Custom systems only.")

    @model_validator(mode="after")
    def _known(self) -> MissionConfig:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}")
        if self.graph is None:
            if self.environment not in ENVIRONMENTS:
                raise ValueError(f"unknown environment {self.environment!r}")
            if self.initial_failures:
                raise ValueError("initial_failures applies to custom systems only")
        else:
            known = {n.id for n in self.graph.nodes}
            missing = [i for i in self.initial_failures if i not in known]
            if missing:
                raise ValueError(f"initial_failures references unknown nodes {missing}")
            if len(known) > MAX_SIZE:
                raise ValueError(f"custom systems are limited to {MAX_SIZE} nodes")
        if self.epoch_len > self.steps:
            raise ValueError("epoch_len cannot exceed steps")
        return self

    def scenario(self) -> Scenario:
        if self.graph is not None:
            return Scenario(self.graph, tuple(self.initial_failures), ())
        return ENVIRONMENTS[self.environment].generate(
            size=self.size, steps=self.steps, seed=self.seed
        )


class MissionMetrics(BaseModel):
    """Outcome measured on the hidden world."""

    loss: float
    failed_share: float  # criticality-weighted, averaged over the mission
    peak_failed_share: float
    availability: float
    final_availability: float
    spent: float
    decisions: int
    actions: int
    violations_proposed: int  # deny findings on raw proposals, before the gate
    plans_corrected: int
    approvals_requested: int
    decision_latency_ms: float  # mean per decision
    rollouts: int
    usage: Usage


Event = dict[str, Any]
Sink = Callable[[Event], None]

#: Fields that legitimately differ between two executions of the same configuration.
VOLATILE = frozenset({"t_ms", "latency_ms", "decision_latency_ms"})


class _State(TypedDict):
    proposal: list[dict[str, Any]]
    plan: list[dict[str, Any]]
    verdict: dict[str, Any]


class Mission:
    """One episode. Call :meth:`start`, then :meth:`resume` each time approval is awaited."""

    def __init__(
        self, config: MissionConfig, sink: Sink | None = None, run_id: str | None = None
    ) -> None:
        self.config = config
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.events: list[Event] = []
        self._sink = sink
        self._t0 = time.perf_counter()
        self.strategy = build_strategy(config.strategy, config.reasoner)
        scenario = config.scenario()
        self.graph = scenario.graph
        self.world = World(
            scenario.graph,
            initial_failures=scenario.initial_failures,
            shocks=scenario.shocks,
            steps=config.steps,
            epoch_len=config.epoch_len,
            uncertainty=config.uncertainty,
            seed=config.seed,
        )
        self.estimate, self.hidden_edges = estimated_system(
            scenario.graph, self.world.system, self.world.sensors, config.seed
        )
        self.filter = BeliefFilter(self.estimate, self.world.sensors)
        self.policy = PolicyEngine.for_domain(scenario.graph.domain)
        environment = ENVIRONMENTS.get(scenario.graph.domain)
        self.action_names = (
            environment.action_names if environment else {a.value: a.value for a in ActionType}
        )
        self.failed_term = environment.failed_term if environment else "failed"
        self.reading = np.full(self.world.system.n, -1, np.int8)
        self.epoch = 0
        self.spent = 0.0
        self.context: DecisionContext | None = None
        self.pending: dict[str, Any] | None = None
        self.result: MissionMetrics | None = None
        self._failed: list[float] = []
        self._service: list[float] = []
        self._latencies: list[float] = []
        self._counts = {"actions": 0, "violations": 0, "corrected": 0, "approvals": 0}
        self._rollouts = 0
        self._usage = Usage()

    # Public interface -------------------------------------------------------------------

    def start(self) -> None:
        self.emit(
            "run_started",
            config=self.config.model_dump(mode="json", exclude={"graph"}),
            graph=self.graph.model_dump(mode="json"),
            hidden_edges=[list(e) for e in self.hidden_edges],
            action_names=self.action_names,
            failed_term=self.failed_term,
            base_costs={k.value: v for k, v in BASE_COST.items()},
        )
        self._sense(first=True)
        self._emit_step()
        self._invoke({"proposal": [], "plan": [], "verdict": {}})

    def resume(self, approved: bool, actor: str, note: str = "") -> None:
        if self.pending is None:
            raise RuntimeError("the mission is not waiting for approval")
        self.pending = None
        self._invoke(Command(resume={"approved": approved, "actor": actor, "note": note}))

    @property
    def finished(self) -> bool:
        return self.result is not None

    def digest(self) -> str:
        return trace_digest(self.events)

    def emit(self, kind: str, **data: Any) -> None:
        event = {
            "seq": len(self.events),
            "type": kind,
            "step": self.world.t,
            "epoch": self.epoch,
            "t_ms": round((time.perf_counter() - self._t0) * 1000, 2),
            **data,
        }
        self.events.append(event)
        if self._sink:
            self._sink(event)

    def _invoke(self, payload: Any) -> None:
        config: Any = {
            "configurable": {"thread_id": self.run_id},
            "recursion_limit": 10 * (self.config.steps // self.config.epoch_len + 2),
            "run_name": f"mission:{self.config.strategy}",
        }
        output = _GRAPH.invoke(payload, config=config, context=_Context(self))
        waiting = output.get("__interrupt__")
        if waiting:
            self.pending = waiting[0].value
        else:
            _SAVER.delete_thread(self.run_id)

    # Steps of the loop ------------------------------------------------------------------

    @property
    def remaining(self) -> float:
        return max(0.0, self.config.constraints.total_budget - self.spent)

    @property
    def epochs_left(self) -> int:
        return int(np.ceil((self.config.steps - self.world.t) / self.config.epoch_len))

    def build_context(self) -> DecisionContext:
        """Assemble what the strategy may see: estimates, belief, limits."""
        cfg, world = self.config, self.world
        privileged = self.strategy.family == "reference"
        system = world.system if privileged else self.estimate
        belief = world.state.failed if privileged else self.filter.p
        left = cfg.steps - world.t
        simulator = PlanSimulator(
            system,
            belief,
            world.persistent,
            horizon=left,
            outcome_share=left / cfg.steps,
            epoch_len=cfg.epoch_len,
            total_budget=cfg.constraints.total_budget,
            weights=cfg.weights,
            parameter_sigma=0.0 if privileged else world.sensors.parameter_sigma,
            seed=cfg.seed * 1009 + self.epoch,
            hazard_scale=world.hazard_scale if privileged else 1.0,
            edge_scale=world.edge_scale if privileged else 1.0,
        )
        return DecisionContext(
            graph=self.graph,
            system=system,
            belief=belief.copy(),
            reading=self.reading.copy(),
            simulator=simulator,
            policy=self.policy,
            constraints=cfg.constraints,
            # Front-loading is useful against cascades, so each decision may use up to
            # 1.5 times an equal share of what is left.
            allowance=min(self.remaining, 1.5 * self.remaining / max(1, self.epochs_left)),
            remaining_budget=self.remaining,
            step=world.t,
            epoch=self.epoch,
            epochs_left=self.epochs_left,
            seed=cfg.seed,
            action_names=self.action_names,
            failed_term=self.failed_term,
            emit=self.emit,
        )

    def decide(self) -> Decision:
        self.context = ctx = self.build_context()
        self.emit(
            "decision_started",
            strategy=self.strategy.key,
            allowance=round(ctx.allowance, 3),
            remaining_budget=round(ctx.remaining_budget, 3),
        )
        start = time.perf_counter()
        decision = self.strategy.decide(ctx)
        elapsed = time.perf_counter() - start
        key = self.strategy.key
        self._latencies.append(elapsed * 1000)
        self._rollouts += ctx.simulator.rollouts
        self._usage.add(decision.usage)
        metrics.DECISION_LATENCY.labels(strategy=key).observe(elapsed)
        metrics.ROLLOUTS.labels(strategy=key).inc(ctx.simulator.rollouts)
        metrics.LLM_TOKENS.labels(key, "input").inc(decision.usage.input_tokens)
        metrics.LLM_TOKENS.labels(key, "output").inc(decision.usage.output_tokens)
        metrics.LLM_COST.labels(strategy=key).inc(decision.usage.cost_usd)
        self.emit(
            "proposal",
            actions=[a.model_dump(mode="json") for a in decision.actions],
            rationale=decision.rationale,
            diagnostics=decision.diagnostics,
            rollouts=ctx.simulator.rollouts,
            latency_ms=round(elapsed * 1000, 2),
        )
        return decision

    def gate(self, proposal: list[Action]) -> tuple[list[Action], Verdict]:
        """Final policy check. Illegal plans are cut down to a legal subset."""
        assert self.context is not None
        verdict = self.context.check(proposal, channel="gate")
        for f in verdict.findings:
            metrics.POLICY_FINDINGS.labels(rule=f.rule, effect=f.effect).inc()
        self._counts["violations"] += len(verdict.denials)
        self.emit("policy_verdict", plan=[a.key for a in proposal], verdict=verdict.model_dump())
        if verdict.allowed:
            return proposal, verdict
        self._counts["corrected"] += 1
        plan, verdict = self.reduce(proposal, {"deny"})
        self.emit("plan_corrected", plan=[a.key for a in plan], verdict=verdict.model_dump())
        return plan, verdict

    def reduce(self, plan: list[Action], effects: Collection[str]) -> tuple[list[Action], Verdict]:
        """Drop actions until no finding with one of ``effects`` remains.

        Plan-level findings name no action. The last one goes first, because strategies list
        actions in order of importance.
        """
        assert self.context is not None
        while True:
            verdict = self.context.check(plan, channel="gate")
            blocking = [f for f in verdict.findings if f.effect in effects]
            if not blocking:
                return plan, verdict
            if not plan:
                raise RuntimeError(f"policy rejects even the empty plan: {blocking}")
            named = {f.action for f in blocking if f.action}
            plan = [a for a in plan if a.key not in named] if named else plan[:-1]

    def request(self, plan: list[Action], verdict: dict[str, Any]) -> dict[str, Any]:
        reasons = [f for f in verdict["findings"] if f["effect"] == "require_approval"]
        return {
            "plan": [a.model_dump(mode="json") for a in plan],
            "reasons": reasons,
            "cost": self.context.cost(plan) if self.context else 0.0,
        }

    def settle(self, plan: list[Action], answer: dict[str, Any]) -> list[Action]:
        outcome = "approved" if answer["approved"] else "rejected"
        metrics.APPROVALS.labels(outcome=outcome).inc()
        if not answer["approved"]:
            plan, _ = self.reduce(plan, {"deny", "require_approval"})
        self.emit("approval_decided", plan=[a.key for a in plan], **answer)
        return plan

    def execute(self, plan: list[Action]) -> None:
        ctx = self.context
        assert ctx is not None
        cost = ctx.cost(plan)
        forecast = ctx.simulator.forecast(plan)
        waiting = ctx.simulator.forecast([])
        self.emit(
            "intervention",
            actions=[a.model_dump(mode="json") for a in plan],
            cost=round(cost, 3),
            forecast={
                "from_step": self.world.t,
                "availability_mean": forecast.availability_mean,
                "availability_p10": forecast.availability_p10,
                "availability_p90": forecast.availability_p90,
                "waiting_mean": waiting.availability_mean,
            },
        )
        self.spent += cost
        self._counts["actions"] += len(plan)
        self.world.intervene(plan)
        for _ in range(min(self.config.epoch_len, self.config.steps - self.world.t)):
            self.filter.predict(self.world.current_effects())
            shocks = self.world.advance()
            self._sense()
            for s in shocks:
                self.emit("shock", label=s.label, targets=s.targets)
            self._emit_step()
        self.epoch += 1

    def finish(self) -> None:
        w, cfg = self.config.weights, self.config
        failed, service = float(np.mean(self._failed)), float(np.mean(self._service))
        share = self.spent / cfg.constraints.total_budget
        self.result = MissionMetrics(
            loss=round(w.risk * failed + w.service * (1 - service) + w.cost * share, 6),
            failed_share=round(failed, 6),
            peak_failed_share=round(max(self._failed), 6),
            availability=round(service, 6),
            final_availability=round(self._service[-1], 6),
            spent=round(self.spent, 3),
            decisions=self.epoch,
            actions=self._counts["actions"],
            violations_proposed=self._counts["violations"],
            plans_corrected=self._counts["corrected"],
            approvals_requested=self._counts["approvals"],
            decision_latency_ms=round(float(np.mean(self._latencies)), 3),
            rollouts=self._rollouts,
            usage=self._usage,
        )
        self.emit("run_finished", metrics=self.result.model_dump())

    def note_approval(self) -> None:
        self._counts["approvals"] += 1

    def _sense(self, first: bool = False) -> None:
        self.reading = self.world.observe()
        self.filter.update(self.reading, self.world.inspected)
        if not first:
            weight = self.world.system.weight
            self._failed.append(float(self.world.state.failed @ weight))
            self._service.append(float(self.world.state.service @ weight))

    def _emit_step(self) -> None:
        state, weight = self.world.state, self.world.system.weight
        self.emit(
            "step",
            failed=[int(x) for x in state.failed],
            service=_round(state.service),
            belief=_round(self.filter.p),
            reading=[int(x) for x in self.reading],
            failed_share=round(float(state.failed @ weight), 4),
            availability=round(float(state.service @ weight), 4),
            believed_failed_share=round(float(self.filter.p @ weight), 4),
        )


def trace_digest(events: list[Event]) -> str:
    """Hash of a run's events without timing, to prove that two executions are identical."""

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in VOLATILE}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return round(value, 6) if isinstance(value, float) else value

    text = json.dumps([clean(e) for e in events], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def run_mission(config: MissionConfig) -> Mission:
    """Run a mission to its end with the simulated approver."""
    mission = Mission(config.model_copy(update={"auto_approve": True}))
    mission.start()
    return mission


def _round(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in x]


# Graph -----------------------------------------------------------------------------------
# State holds only plain data, so checkpoints stay serialisable. The world lives in the
# mission object, which is passed as runtime context.


@dataclass
class _Context:
    mission: Mission


def _load(plan: list[dict[str, Any]]) -> list[Action]:
    return [Action(**a) for a in plan]


def _dump(plan: list[Action]) -> list[dict[str, Any]]:
    return [a.model_dump(mode="json") for a in plan]


def _decide(state: _State, runtime: Runtime[_Context]) -> dict[str, Any]:
    return {"proposal": _dump(runtime.context.mission.decide().actions)}


def _gate(state: _State, runtime: Runtime[_Context]) -> dict[str, Any]:
    plan, verdict = runtime.context.mission.gate(_load(state["proposal"]))
    return {"plan": _dump(plan), "verdict": verdict.model_dump()}


def _after_gate(state: _State) -> str:
    return "ask" if state["verdict"]["requires_approval"] else "execute"


def _ask(state: _State, runtime: Runtime[_Context]) -> dict[str, Any]:
    mission = runtime.context.mission
    mission.note_approval()
    mission.emit("approval_required", **mission.request(_load(state["plan"]), state["verdict"]))
    return {}


def _approve(state: _State, runtime: Runtime[_Context]) -> dict[str, Any]:
    # LangGraph re-runs this node from its first line on resume, so nothing with a side effect
    # may come before the interrupt.
    mission, plan = runtime.context.mission, _load(state["plan"])
    if mission.config.auto_approve:
        answer = {"approved": True, "actor": "simulated approver", "note": ""}
    else:
        answer = interrupt(mission.request(plan, state["verdict"]))
    return {"plan": _dump(mission.settle(plan, answer))}


def _execute(state: _State, runtime: Runtime[_Context]) -> dict[str, Any]:
    runtime.context.mission.execute(_load(state["plan"]))
    return {}


def _after_execute(state: _State, runtime: Runtime[_Context]) -> str:
    return (
        "decide"
        if runtime.context.mission.world.t < runtime.context.mission.config.steps
        else "finish"
    )


def _finish(state: _State, runtime: Runtime[_Context]) -> dict[str, Any]:
    runtime.context.mission.finish()
    return {}


_SAVER = InMemorySaver()


def _build() -> Any:
    graph = StateGraph(_State, context_schema=_Context)
    graph.add_node("decide", _decide)
    graph.add_node("gate", _gate)
    graph.add_node("ask", _ask)
    graph.add_node("approve", _approve)
    graph.add_node("execute", _execute)
    graph.add_node("finish", _finish)
    graph.add_edge(START, "decide")
    graph.add_edge("decide", "gate")
    graph.add_conditional_edges("gate", _after_gate, ["ask", "execute"])
    graph.add_edge("ask", "approve")
    graph.add_edge("approve", "execute")
    graph.add_conditional_edges("execute", _after_execute, ["decide", "finish"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=_SAVER, name="mission")


_GRAPH = _build()
