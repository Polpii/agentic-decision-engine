"""Runs missions in worker threads and keeps the live ones in memory."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from adie.agents.providers import get_reasoner
from adie.api.store import Store
from adie.observability import metrics
from adie.policy.access import Principal
from adie.runtime.mission import Mission, MissionConfig

log = logging.getLogger("adie.runs")


class RunError(Exception):
    """A request that conflicts with the state of a run."""


class RunManager:
    def __init__(self, store: Store, *, workers: int = 4, max_live: int = 32) -> None:
        self.store = store
        self._max_live = max_live
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="mission")
        self._live: dict[str, Mission] = {}
        self._owners: dict[str, str] = {}
        self._claimed: set[str] = set()  # runs whose pending plan has been answered
        self._lock = threading.Lock()

    def submit(self, config: MissionConfig, owner: Principal) -> str:
        mission = Mission(config)
        with self._lock:
            if len(self._live) >= self._max_live:
                raise RunError("too many open runs, finish or decide some first")
            self._live[mission.run_id] = mission
            self._owners[mission.run_id] = owner.name
        self.store.add_run(mission.run_id, owner.name, config.model_dump(mode="json"))
        self._pool.submit(self._advance, mission, mission.start)
        return mission.run_id

    def decide(self, run_id: str, *, approved: bool, actor: Principal, note: str) -> None:
        with self._lock:
            mission = self._live.get(run_id)
            if mission is None or mission.pending is None or run_id in self._claimed:
                raise RunError("this run is not waiting for approval")
            if self._owners[run_id] == actor.name:
                raise PermissionError("the person who started a run cannot approve its plans")
            self._claimed.add(run_id)
            pending = mission.pending
        self.store.audit(
            actor.name,
            actor.role,
            "plan.approve" if approved else "plan.reject",
            run_id,
            {"plan": pending["plan"], "reasons": pending["reasons"], "note": note},
        )
        self.store.set_status(run_id, "running")
        metrics.AWAITING.dec()

        def resume() -> None:
            try:
                mission.resume(approved, actor.name, note)
            finally:
                with self._lock:
                    self._claimed.discard(run_id)

        self._pool.submit(self._advance, mission, resume)

    def status(self, run_id: str) -> tuple[str, list[dict[str, Any]]] | None:
        """Current status and events of a live run, or None once it is closed."""
        with self._lock:
            mission = self._live.get(run_id)
            claimed = run_id in self._claimed
        if mission is None:
            return None
        waiting = mission.pending is not None and not claimed
        return ("awaiting_approval" if waiting else "running"), mission.events

    def replay(self, run: dict[str, Any]) -> dict[str, Any]:
        """Execute a finished run again and compare the two traces."""
        config = MissionConfig(**run["config"])
        if not get_reasoner(config.reasoner).deterministic:
            raise RunError("runs that used a language model cannot be replayed exactly")
        answers = [e for e in run["events"] if e["type"] == "approval_decided"]
        mission = Mission(config)
        mission.start()
        while mission.pending is not None:
            a = answers[sum(e["type"] == "approval_decided" for e in mission.events)]
            mission.resume(a["approved"], a["actor"], a["note"])
        return {
            "identical": mission.digest() == run["digest"],
            "original_digest": run["digest"],
            "replay_digest": mission.digest(),
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _advance(self, mission: Mission, action: Any) -> None:
        run_id, strategy = mission.run_id, mission.config.strategy
        try:
            action()
        except Exception as exc:
            log.exception("run failed", extra={"run_id": run_id, "strategy": strategy})
            self._close(mission, "failed", error=f"{type(exc).__name__}: {exc}"[:500])
            return
        if mission.finished:
            self._close(mission, "finished")
        else:
            metrics.AWAITING.inc()
            self.store.set_status(run_id, "awaiting_approval")

    def _close(self, mission: Mission, status: str, error: str | None = None) -> None:
        result = mission.result.model_dump() if mission.result else None
        self.store.close_run(
            mission.run_id,
            status=status,
            events=mission.events,
            metrics=result,
            digest=mission.digest() if mission.finished else None,
            error=error,
        )
        with self._lock:
            self._live.pop(mission.run_id, None)
            self._owners.pop(mission.run_id, None)
        metrics.RUNS.labels(strategy=mission.config.strategy, status=status).inc()
        log.info(
            "run closed",
            extra={"run_id": mission.run_id, "status": status, "strategy": mission.config.strategy},
        )
