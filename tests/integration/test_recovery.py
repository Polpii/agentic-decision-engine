"""What happens to runs, answers and data when the service stops."""

from __future__ import annotations

import sqlite3
import time

import pytest
from typer.testing import CliRunner

from adie.api.manager import MAX_RECOVERIES, RunManager
from adie.api.store import Store
from adie.api.workers import WorkerDied
from adie.cli import app as cli
from adie.policy.access import Principal
from adie.runtime.mission import Mission, MissionConfig

ANN, BOB = Principal("ann", "analyst"), Principal("bob", "approver")


@pytest.fixture(scope="module")
def config() -> MissionConfig:
    """A mission that needs two human answers."""
    config = MissionConfig(
        size=18, steps=18, seed=15, strategy="greedy_mc", constraints={"total_budget": 12}
    )
    mission = Mission(config)
    mission.start()
    for _ in range(2):
        assert mission.pending is not None, "pick another seed"
        mission.resume(True, "bob", "ok")
    return config


@pytest.fixture
def service(tmp_path):
    """Opens the same database again and again, and always closes what a failed test left open."""
    opened: list[tuple[Store, RunManager]] = []

    def start(workers: int = 0) -> tuple[Store, RunManager]:
        store = Store(tmp_path / "runs.db")
        opened.append((store, RunManager(store, workers=workers)))
        return opened[-1]

    yield start
    for store, runs in opened:
        runs.close()
        store.close()


def wait(store: Store, run_id: str, *statuses: str) -> dict:
    deadline = time.time() + 90
    while time.time() < deadline:
        run = store.get_run(run_id, events=True)
        assert run is not None
        if run["status"] in statuses:
            return run
        time.sleep(0.01)
    raise AssertionError(f"run stuck in {run['status']}: {run['error']}")


def test_a_run_survives_restarts_and_ends_the_same(service, config):
    straight = Mission(config)
    straight.start()
    while straight.pending is not None:
        straight.resume(True, "bob", "ok")

    store, runs = service()
    run_id = runs.submit(config, ANN)
    while wait(store, run_id, "awaiting_approval", "finished")["status"] != "finished":
        runs.close()
        store.close()
        store, runs = service()
        assert runs.recover() == 1
        while runs.status(run_id)[0] != "awaiting_approval":
            time.sleep(0.01)
        with pytest.raises(PermissionError):  # the owner is remembered too
            runs.decide(run_id, approved=True, actor=ANN, note="")
        runs.decide(run_id, approved=True, actor=BOB, note="ok")
    run = store.get_run(run_id)
    assert run["digest"] == straight.digest()
    assert run["metrics"]["loss"] == straight.result.loss


def test_an_answer_is_kept_when_the_service_stops_right_after_it(service, config):
    store, runs = service()
    run_id = runs.submit(config, ANN)
    wait(store, run_id, "awaiting_approval")
    runs.close()
    store.answer(run_id, approved=False, actor="bob", note="too risky")  # and nothing else ran
    store.close()

    store, runs = service()
    runs.recover()
    answered: list[dict] = []
    while not answered:
        live = runs.status(run_id)
        events = live[1] if live else store.get_run(run_id, events=True)["events"]
        answered = [e for e in events if e["type"] == "approval_decided"]
        time.sleep(0.01)
    assert answered[0]["note"] == "too risky"
    assert not answered[0]["approved"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"checkpoint": "0" * 64}, "engine changed"),
        ({"recoveries": MAX_RECOVERIES}, "several restarts"),
        ({"config": '{"reasoner": "ollama:any"}'}, "language model"),
        ({"config": '{"environment": "gone"}'}, "unknown environment"),
    ],
)
def test_runs_that_cannot_continue_say_why(service, tmp_path, config, change, reason):
    store, runs = service()
    run_id = runs.submit(config, ANN)
    wait(store, run_id, "awaiting_approval")
    runs.close()
    store.close()
    with sqlite3.connect(tmp_path / "runs.db") as db:
        ((column, value),) = change.items()
        db.execute(f"UPDATE runs SET {column} = ?", (value,))
    db.close()

    store, runs = service()
    runs.recover()
    assert reason in wait(store, run_id, "failed")["error"]


def test_a_worker_that_dies_is_replaced_without_losing_the_run(service, config):
    expected = Mission(config)
    expected.start()
    while expected.pending is not None:
        expected.resume(True, "bob", "ok")

    store, runs = service(workers=1)
    runs.warm_up()
    run_id = runs.submit(config, ANN)
    deaths = 0
    while wait(store, run_id, "awaiting_approval", "finished")["status"] != "finished":
        while runs.status(run_id)[0] != "awaiting_approval":
            time.sleep(0.01)
        if not deaths:  # it dies while nobody looks, and forgets the paused mission
            runs._workers[0]._process.kill()
            deaths += 1
        runs.decide(run_id, approved=True, actor=BOB, note="ok")
    run = store.get_run(run_id, events=True)
    assert deaths == 1
    assert run["digest"] == expected.digest()
    assert [e["seq"] for e in run["events"]] == list(range(len(expected.events)))
    assert runs.replay(run)["identical"]


def test_a_run_that_kills_its_worker_is_given_up(service, config, monkeypatch):
    def die(self, task, emit):
        raise WorkerDied

    monkeypatch.setattr("adie.api.workers.Desk.work", die)
    store, runs = service()
    run_id = runs.submit(config, ANN)
    assert "stopped twice" in wait(store, run_id, "failed")["error"]


def test_stopping_is_quick_and_leaves_running_missions_for_the_next_start(service, config):
    store, runs = service(workers=1)
    ids = [runs.submit(config, ANN) for _ in range(3)]
    start = time.perf_counter()
    runs.close()
    assert time.perf_counter() - start < 10
    assert {store.get_run(i)["status"] for i in ids} == {"running"}


def test_old_databases_are_upgraded_and_newer_ones_refused(tmp_path):
    from adie.api.store import _MIGRATIONS

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.executescript(_MIGRATIONS[0])  # as written before versions were recorded
        db.execute(
            "INSERT INTO runs (id, created_at, created_by, status, config) "
            "VALUES ('r1', '2026-12-01', 'ann', 'finished', '{}')"
        )
    db.close()
    store = Store(path)
    assert store.get_run("r1")["recoveries"] == 0
    assert store.answers("r1") == []
    store.close()
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(RuntimeError, match="newer version"):
        Store(path)


def test_backup_while_in_use(tmp_path):
    store = Store(tmp_path / "live.db")
    store.add_run("r1", "ann", {"seed": 1})
    command = ["backup", str(tmp_path / "copy.db"), "--database", str(tmp_path / "live.db")]
    assert CliRunner().invoke(cli, command).exit_code == 0
    assert CliRunner().invoke(cli, command).exit_code != 0  # never overwrites
    store.close()
    copy = Store(tmp_path / "copy.db")
    assert copy.get_run("r1")["config"] == {"seed": 1}
    copy.close()
