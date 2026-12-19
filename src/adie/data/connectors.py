"""Data connectors. Each returns raw node and edge rows, and nothing more."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

Row = dict[str, Any]


@dataclass(frozen=True)
class RawTables:
    nodes: list[Row]
    edges: list[Row]
    source: str


class Connector(Protocol):
    def extract(self) -> RawTables: ...


def _read_csv(text: str) -> list[Row]:
    # Excel writes a byte-order mark, and European exports use semicolons.
    text = text.removeprefix("\ufeff")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


@dataclass(frozen=True)
class CsvText:
    """CSV content already in memory, e.g. an upload."""

    nodes: str
    edges: str
    source: str = "upload"

    def extract(self) -> RawTables:
        return RawTables(_read_csv(self.nodes), _read_csv(self.edges), self.source)


@dataclass(frozen=True)
class CsvFiles:
    nodes: Path
    edges: Path

    def extract(self) -> RawTables:
        return RawTables(
            _read_csv(self.nodes.read_text("utf-8")),
            _read_csv(self.edges.read_text("utf-8")),
            f"{self.nodes.name}, {self.edges.name}",
        )


@dataclass(frozen=True)
class JsonFile:
    """A JSON object with ``nodes`` and ``edges`` lists."""

    path: Path

    def extract(self) -> RawTables:
        return _from_payload(json.loads(self.path.read_text("utf-8")), self.path.name)


@dataclass(frozen=True)
class SqliteTables:
    """Tables or views of a SQLite file, opened read-only."""

    path: Path
    nodes_table: str = "nodes"
    edges_table: str = "edges"

    def extract(self) -> RawTables:
        connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            return RawTables(
                self._read(connection, self.nodes_table),
                self._read(connection, self.edges_table),
                self.path.name,
            )
        finally:
            connection.close()

    @staticmethod
    def _read(connection: sqlite3.Connection, table: str) -> list[Row]:
        known = {
            r["name"]
            for r in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            )
        }
        if table not in known:  # also rules out SQL injection through the table name
            raise ValueError(f"no table {table!r} in the database")
        return [dict(r) for r in connection.execute(f'SELECT * FROM "{table}"')]  # noqa: S608


@dataclass(frozen=True)
class HttpJson:
    """A REST endpoint returning ``{"nodes": [...], "edges": [...]}``.

    Only reachable from the command line. The API does not fetch URLs given by clients.
    """

    url: str
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 15.0
    transport: httpx.BaseTransport | None = None

    def extract(self) -> RawTables:
        transport = self.transport or httpx.HTTPTransport(retries=2)
        with httpx.Client(timeout=self.timeout, transport=transport) as client:
            response = client.get(self.url, headers=self.headers)
            response.raise_for_status()
        return _from_payload(response.json(), self.url)


def _from_payload(payload: Any, source: str) -> RawTables:
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        raise ValueError("expected a JSON object with a 'nodes' list")
    return RawTables(payload["nodes"], payload.get("edges") or [], source)
