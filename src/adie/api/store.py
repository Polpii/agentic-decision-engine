"""SQLite persistence for finished runs and the audit trail."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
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
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)
            # Missions live in memory, so those open during a restart cannot continue.
            self._db.execute(
                "UPDATE runs SET status = 'failed', error = 'interrupted by a restart' "
                "WHERE status NOT IN ('finished', 'failed')"
            )

    def add_run(self, run_id: str, actor: str, config: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO runs (id, created_at, created_by, status, config) "
                "VALUES (?, ?, ?, 'running', ?)",
                (run_id, now(), actor, json.dumps(config)),
            )

    def set_status(self, run_id: str, status: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))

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
