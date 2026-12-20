"""SQLite persistence for runs, human answers and the audit trail."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Each entry upgrades the database by one version, kept in ``PRAGMA user_version``.
_MIGRATIONS = (
    """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    status TEXT NOT NULL,
    config TEXT NOT NULL,
    metrics TEXT,
    digest TEXT,
    error TEXT,
    events TEXT
);
CREATE INDEX IF NOT EXISTS runs_by_date ON runs (created_at DESC);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    actor TEXT NOT NULL,
    role TEXT NOT NULL,
    action TEXT NOT NULL,
    run_id TEXT,
    detail TEXT NOT NULL
);
""",
    """
ALTER TABLE runs ADD COLUMN checkpoint TEXT;
ALTER TABLE runs ADD COLUMN recoveries INTEGER NOT NULL DEFAULT 0;
CREATE TABLE answers (
    run_id TEXT NOT NULL REFERENCES runs (id),
    position INTEGER NOT NULL,
    approved INTEGER NOT NULL,
    actor TEXT NOT NULL,
    note TEXT NOT NULL,
    PRIMARY KEY (run_id, position)
);
""",
)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode = WAL")  # readers do not block the writer
            self._db.execute("PRAGMA busy_timeout = 5000")
            (version,) = self._db.execute("PRAGMA user_version").fetchone()
            if version > len(_MIGRATIONS):
                raise RuntimeError("this database was written by a newer version of ADIE")
            for number, script in enumerate(_MIGRATIONS[version:], version + 1):
                self._db.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")

    def add_run(self, run_id: str, actor: str, config: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO runs (id, created_at, created_by, status, config) "
                "VALUES (?, ?, ?, 'running', ?)",
                (run_id, now(), actor, json.dumps(config)),
            )

    def pause(self, run_id: str, checkpoint: str) -> None:
        """Wait for a person. ``checkpoint`` proves later that a resumed run is the same one."""
        with self._lock, self._db:
            self._db.execute(
                "UPDATE runs SET status = 'awaiting_approval', checkpoint = ? WHERE id = ?",
                (checkpoint, run_id),
            )

    def answer(self, run_id: str, *, approved: bool, actor: str, note: str) -> None:
        """Record a human answer before anything acts on it, so that a crash cannot lose it."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO answers SELECT ?, count(*), ?, ?, ? FROM answers WHERE run_id = ?",
                (run_id, approved, actor, note, run_id),
            )
            self._db.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run_id,))

    def answers(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT approved, actor, note FROM answers WHERE run_id = ? ORDER BY position",
                (run_id,),
            ).fetchall()
        return [{**dict(r), "approved": bool(r["approved"])} for r in rows]

    def open_runs(self) -> list[dict[str, Any]]:
        """Runs that were open when the service stopped, oldest first."""
        with self._lock, self._db:
            unfinished = "status NOT IN ('finished', 'failed')"
            self._db.execute(f"UPDATE runs SET recoveries = recoveries + 1 WHERE {unfinished}")  # noqa: S608
            rows = self._db.execute(
                f"SELECT * FROM runs WHERE {unfinished} ORDER BY created_at"  # noqa: S608
            ).fetchall()
        return [_decode(r) for r in rows]

    def check(self) -> None:
        """Raise if the database cannot be written."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.rollback()

    def backup(self, path: str | Path) -> None:
        """Copy the database while it is in use."""
        target = sqlite3.connect(str(path))
        try:
            with self._lock:
                self._db.backup(target)
        finally:
            target.close()

    def close_run(
        self,
        run_id: str,
        *,
        status: str,
        events: list[dict[str, Any]],
        metrics: dict[str, Any] | None = None,
        digest: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE runs SET status = ?, metrics = ?, digest = ?, error = ?, events = ? "
                "WHERE id = ?",
                (status, json.dumps(metrics), digest, error, json.dumps(events), run_id),
            )

    def list_runs(self, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, created_at, created_by, status, config, metrics, digest, error "
                "FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_decode(r) for r in rows]

    def get_run(self, run_id: str, *, events: bool = False) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        out = _decode(row)
        if not events:
            out.pop("events")
        return out

    def audit(self, actor: str, role: str, action: str, run_id: str | None, detail: Any) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO audit (at, actor, role, action, run_id, detail) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (now(), actor, role, action, run_id, json.dumps(detail)),
            )

    def audit_trail(self, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    out = dict(row)
    for key in ("config", "metrics", "events"):
        if key in out:
            out[key] = json.loads(out[key]) if out[key] else None
    return out
