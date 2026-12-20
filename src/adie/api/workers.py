"""Where missions are computed.

Python computes one thing at a time per process, so missions run in worker processes. A worker keeps
its paused missions in memory. If it dies or has forgotten one, the mission is executed again from
its configuration and the answers people gave, which leads to the same state.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import wait
from typing import Any

from adie.agents.providers import get_reasoner
from adie.runtime.mission import Mission, MissionConfig

Event = dict[str, Any]
#: Paused missions a worker keeps. The oldest is forgotten first, and executed again if needed.
KEPT = 32


class WorkerDied(Exception):
    """The process ended without an answer, for example because it ran out of memory."""


@dataclass(frozen=True)
class Task:
    """Bring a mission to its next pause or to its end."""

    run_id: str
    config: dict[str, Any]
    answers: tuple[dict[str, Any], ...] = ()
    checkpoint: str | None = None  # digest at the latest pause that was recorded
    started: bool = False  # it was executed before, at least partly


@dataclass(frozen=True)
class Outcome:
    digest: str | None = None
    pending: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    error: str | None = None


class Desk:
    """Executes tasks one by one, in a worker process or in the calling one."""

    def __init__(self) -> None:
        self._missions: dict[str, tuple[Mission, int]] = {}  # with the number of answers used
        self._emit: Callable[[Event], None] = lambda event: None

    def work(self, task: Task, emit: Callable[[Event], None]) -> Outcome:
        """Events of an execution from the start are emitted again. ``seq`` identifies them."""
        self._emit = emit
        try:
            return self._work(task)
        except Exception as exc:
            return Outcome(error=f"{type(exc).__name__}: {exc}"[:500])

    def _work(self, task: Task) -> Outcome:
        mission, used = self._missions.pop(task.run_id, (None, 0))
        if mission is None or used >= len(task.answers):
            config, used = MissionConfig(**task.config), 0
            if task.started and not get_reasoner(config.reasoner).deterministic:
                return Outcome(error="interrupted while a language model was deciding")
            mission = Mission(config, lambda event: self._emit(event), task.run_id)
            mission.start()
        seen = [mission.digest()]
        for answer in task.answers[used:]:
            mission.resume(answer["approved"], answer["actor"], answer["note"])
            seen.append(mission.digest())
        # The recorded pause is the current one, or the one that was just answered.
        if task.checkpoint and task.checkpoint not in seen[-2:]:
            return Outcome(error="the engine changed since this run started, start it again")
        if mission.result:
            return Outcome(seen[-1], metrics=mission.result.model_dump())
        self._missions[task.run_id] = (mission, len(task.answers))
        while len(self._missions) > KEPT:
            self._missions.pop(next(iter(self._missions)))
        return Outcome(seen[-1], pending=mission.pending)


def _serve(link: Any) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the service decides when to stop
    desk = Desk()
    while True:
        try:
            task = link.recv()
            link.send(desk.work(task, link.send))
        except (EOFError, OSError):
            return


class Worker:
    """One process, started when it is first needed. Used by a single thread."""

    def __init__(self) -> None:
        self._process: Any = None
        self._link: Any = None
        self._closed = False
        self._lock = threading.Lock()  # between starting and closing

    def work(self, task: Task, emit: Callable[[Event], None]) -> Outcome:
        link, process = (self._link, self._process) if self._link else self.start()
        try:
            link.send(task)
            while True:
                # A process that dies while starting leaves its link open, so watch both.
                if link not in wait([link, process.sentinel]):
                    raise EOFError
                message = link.recv()
                if isinstance(message, Outcome):
                    return message
                emit(message)
        except (EOFError, OSError) as exc:
            with self._lock:
                self._end()
            raise WorkerDied from exc

    def start(self) -> tuple[Any, Any]:
        """Takes seconds, so the service does it before the first mission."""
        # Workers already use every processor, so more threads in each would only compete.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        context = multiprocessing.get_context("spawn")
        with self._lock:
            if self._closed:
                raise WorkerDied
            ours, theirs = context.Pipe()
            self._process = context.Process(target=_serve, args=(theirs,), daemon=True)
            self._process.start()
            theirs.close()  # so that the end of the process is noticed
            self._link = ours
            return ours, self._process

    def close(self) -> None:
        """Interrupt the work and refuse more. Called by another thread."""
        with self._lock:
            self._closed = True
            self._end()

    def _end(self) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.join(5)
        self._process = self._link = None
