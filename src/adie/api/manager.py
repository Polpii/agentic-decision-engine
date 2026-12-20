"""Keeps track of open missions and hands them to the workers.

A mission is a function of its configuration and of the answers people gave. Both are stored, so
open missions survive a restart of the service.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from adie.agents.providers import get_reasoner
from adie.api.store import Store
from adie.api.workers import Desk, Outcome, Task, Worker, WorkerDied
from adie.observability import metrics
from adie.policy.access import Principal
from adie.runtime.mission import Mission, MissionConfig

log = logging.getLogger("adie.runs")

#: A run that was open during this many restarts may be what stops the service.
MAX_RECOVERIES = 3


class RunError(Exception):
    """A request that conflicts with the state of a run."""


@dataclass
class _Live:
    run_id: str
    config: MissionConfig
    owner: str
    lane: int
    answers: list[dict[str, Any]] = field(default_factory=list)
    checkpoint: str | None = None
    started: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    pending: dict[str, Any] | None = None  # set only while an answer is accepted


def default_workers() -> int:
    """``ADIE_WORKERS``, where 0 means threads of this process. Slower, but easier to debug."""
    fallback = min(4, os.cpu_count() or 1)
    return int(os.environ.get("ADIE_WORKERS", "").strip() or fallback)


class RunManager:
    def __init__(self, store: Store, *, workers: int | None = None, max_live: int = 32) -> None:
        self.store = store
        self._max_live = max_live
        count = default_workers() if workers is None else workers
        # Each lane is one thread with its own worker, so a paused mission finds its process again.
        self._workers: list[Worker | Desk] = (
            [Worker() for _ in range(count)] if count else [Desk() for _ in range(4)]
        )
        self._lanes = [ThreadPoolExecutor(1, f"mission-{k}") for k in range(len(self._workers))]
        self._busy = [0] * len(self._workers)
        self._live: dict[str, _Live] = {}
        self._lock = threading.Lock()
        self._closing = False

    def warm_up(self) -> None:
        """Start the processes now, without waiting for them."""
        for lane, worker in zip(self._lanes, self._workers, strict=True):
            if isinstance(worker, Worker):
                lane.submit(worker.start)

    def submit(self, config: MissionConfig, owner: Principal) -> str:
        run_id = Mission(config, run_id=uuid.uuid4().hex[:12]).run_id  # refuses what cannot run
        with self._lock:
            if len(self._live) >= self._max_live:
                raise RunError("too many open runs, finish or decide some first")
            live = _Live(run_id, config, owner.name, self._quietest())
            self._live[run_id] = live
        self.store.add_run(run_id, owner.name, config.model_dump(mode="json"))
        self._enqueue(live)
        return run_id

    def recover(self) -> int:
        """Continue the runs that a restart interrupted. Returns how many."""
        resumed = 0
        for run in self.store.open_runs():
            try:
                if run["recoveries"] > MAX_RECOVERIES:
                    raise ValueError("interrupted by several restarts")
                config = MissionConfig(**run["config"])
            except ValueError as exc:
                self.store.close_run(run["id"], status="failed", events=[], error=str(exc)[:500])
                continue
            with self._lock:
                live = _Live(run["id"], config, run["created_by"], self._quietest())
                live.answers = self.store.answers(run["id"])
                live.checkpoint, live.started = run["checkpoint"], True
                self._live[live.run_id] = live
            self._enqueue(live)
            resumed += 1
        if resumed:
            log.info("runs resumed after a restart", extra={"count": resumed})
        return resumed

    def decide(self, run_id: str, *, approved: bool, actor: Principal, note: str) -> None:
        with self._lock:
            live = self._live.get(run_id)
            if live is None or live.pending is None:
                raise RunError("this run is not waiting for approval")
            if live.owner == actor.name:
                raise PermissionError("the person who started a run cannot approve its plans")
            pending, live.pending = live.pending, None
        self.store.audit(
            actor.name,
            actor.role,
            "plan.approve" if approved else "plan.reject",
            run_id,
            {"plan": pending["plan"], "reasons": pending["reasons"], "note": note},
        )
        self.store.answer(run_id, approved=approved, actor=actor.name, note=note)
        live.answers.append({"approved": approved, "actor": actor.name, "note": note})
        metrics.AWAITING.dec()
        self._enqueue(live)

    def status(self, run_id: str) -> tuple[str, list[dict[str, Any]]] | None:
        """Current status and events of a live run, or None once it is closed."""
        with self._lock:
            live = self._live.get(run_id)
            if live is None:
                return None
            return ("awaiting_approval" if live.pending else "running"), live.events

    def replay(self, run: dict[str, Any]) -> dict[str, Any]:
        """Execute a finished run again and compare the two traces."""
        config = MissionConfig(**run["config"])
        if not get_reasoner(config.reasoner).deterministic:
            raise RunError("runs that used a language model cannot be replayed exactly")
        answers = [e for e in run["events"] if e["type"] == "approval_decided"]
        # With the simulated approver, the mission answers by itself.
        given = () if config.auto_approve else tuple(answers)
        task = Task(f"replay-{uuid.uuid4().hex}", run["config"], given)
        with self._lock:
            lane = self._quietest()
        try:
            outcome = self._lanes[lane].submit(self._replay, lane, task).result()
        except WorkerDied as exc:
            raise RunError("the replay was interrupted, try again") from exc
        return {
            "identical": outcome.digest == run["digest"],
            "original_digest": run["digest"],
            "replay_digest": outcome.digest,
        }

    def close(self) -> None:
        """Stop now. Open runs stay open in the store and continue at the next start."""
        self._closing = True
        for lane in self._lanes:
            lane.shutdown(wait=False, cancel_futures=True)
        for worker in self._workers:
            if isinstance(worker, Worker):
                worker.close()
        for lane in self._lanes:
            lane.shutdown(wait=True)

    def _quietest(self) -> int:
        lane = min(range(len(self._busy)), key=self._busy.__getitem__)
        self._busy[lane] += 1
        return lane

    def _release(self, lane: int) -> None:
        with self._lock:
            self._busy[lane] -= 1

    def _enqueue(self, live: _Live) -> None:
        try:
            self._lanes[live.lane].submit(self._advance, live)
        except RuntimeError:  # closing: the store has all it takes to continue later
            log.info("run left for the next start", extra={"run_id": live.run_id})

    def _replay(self, lane: int, task: Task) -> Outcome:
        try:
            return self._workers[lane].work(task, lambda event: None)
        finally:
            self._release(lane)

    def _advance(self, live: _Live) -> None:
        def show(event: dict[str, Any]) -> None:
            if event["seq"] == len(live.events):  # an execution from the start repeats the others
                live.events.append(event)
                metrics.observe(event, live.config.strategy)

        outcome = Outcome(error="the worker process stopped twice on this run")
        for _ in range(2):
            if self._closing:
                return
            answers = tuple(live.answers)
            data = live.config.model_dump(mode="json")
            task = Task(live.run_id, data, answers, live.checkpoint, live.started)
            live.started = True
            try:
                outcome = self._workers[live.lane].work(task, show)
                break
            except WorkerDied:
                log.warning("worker stopped", extra={"run_id": live.run_id})
        if self._closing and outcome.error:
            return
        if outcome.pending:
            assert outcome.digest is not None
            live.checkpoint = outcome.digest
            self.store.pause(live.run_id, outcome.digest)  # before anyone can answer
            metrics.AWAITING.inc()
            with self._lock:
                live.pending = outcome.pending
        else:
            self._close(live, outcome)

    def _close(self, live: _Live, outcome: Outcome) -> None:
        status, strategy = "failed" if outcome.error else "finished", live.config.strategy
        self.store.close_run(
            live.run_id,
            status=status,
            events=live.events,
            metrics=outcome.metrics,
            digest=outcome.digest,
            error=outcome.error,
        )
        with self._lock:
            self._live.pop(live.run_id, None)
        self._release(live.lane)
        metrics.RUNS.labels(strategy=strategy, status=status).inc()
        fields = {"run_id": live.run_id, "status": status, "strategy": strategy}
        log.log(
            logging.ERROR if outcome.error else logging.INFO,
            "run closed",
            extra=fields | ({"error": outcome.error} if outcome.error else {}),
        )
