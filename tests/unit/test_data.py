from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from adie.data.connectors import CsvFiles, CsvText, HttpJson, JsonFile, SqliteTables
from adie.data.pipeline import run_pipeline
from adie.runtime.mission import MissionConfig, run_mission

EXAMPLES = Path(__file__).parents[2] / "examples" / "data"


def test_example_system_loads_and_runs():
    result = run_pipeline(CsvFiles(EXAMPLES / "power_nodes.csv", EXAMPLES / "power_edges.csv"))
    assert result.report.rejected == []
    assert result.report.defaults_filled["criticality"] == 1
    hospital = next(n for n in result.graph.nodes if n.id == "hsp-1")
    assert hospital.criticality == 1.0
    assert hospital.tags == ["protected"]
    assert hospital.layer > 0
    mission = run_mission(
        MissionConfig(graph=result.graph, initial_failures=["line-1"], steps=6, epoch_len=3)
    )
    assert mission.finished


def test_bad_rows_are_quarantined_with_a_reason():
    nodes = "id;criticality;colour\na;0.5;red\nb;150%;blue\na;0.1;red\nc;0.2;red\nd;0.2;red\n"
    edges = (
        "source;target;propagation;dependency\n"
        "a;c;0.1;0\na;ghost;0.1;0\na;a;0.1;0\na;c;0.2;0\nc;a;0;0\nc;a;high;0\n"
    )
    result = run_pipeline(CsvText(nodes, edges))
    assert [n.id for n in result.graph.nodes] == ["a", "c", "d"]
    assert len(result.graph.edges) == 1
    reasons = [r.reason for r in result.report.rejected]
    assert len(reasons) == 7
    assert "duplicate id a" in reasons
    assert "unknown node ghost" in reasons
    assert "duplicate link" in reasons
    assert result.report.ignored_columns == ["colour"]
    assert result.report.isolated_nodes == ["d"]


def test_cycles_do_not_break_layering():
    edges = "source,target,propagation\na,b,0.1\nb,a,0.1\nb,c,0.1\n"
    graph = run_pipeline(CsvText("id\na\nb\nc\n", edges)).graph
    assert [n.layer for n in graph.nodes] == [0, 0, 1]


def test_too_few_nodes_is_an_error():
    with pytest.raises(ValueError, match="at least two valid nodes"):
        run_pipeline(CsvText("id\na\n", "source,target\n"))


PAYLOAD = {
    "nodes": [{"id": "a"}, {"id": "b", "type": "pump"}],
    "edges": [{"from": "a", "to": "b", "weight": 0.5}],
}


def test_json_connector(tmp_path):
    path = tmp_path / "system.json"
    path.write_text(json.dumps(PAYLOAD))
    assert run_pipeline(JsonFile(path)).graph.nodes[1].kind == "pump"


def test_sqlite_connector(tmp_path):
    path = tmp_path / "system.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE nodes (id TEXT, importance REAL)")
        db.execute("CREATE TABLE edges (source TEXT, target TEXT, dependency REAL)")
        db.executemany("INSERT INTO nodes VALUES (?, ?)", [("a", 0.2), ("b", 0.9)])
        db.execute("INSERT INTO edges VALUES ('a', 'b', 0.4)")
    db.close()
    assert run_pipeline(SqliteTables(path)).graph.nodes[1].criticality == 0.9
    with pytest.raises(ValueError, match="no table"):
        SqliteTables(path, nodes_table='nodes"; DROP TABLE nodes; --').extract()


def test_http_connector():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer t"
        return httpx.Response(200, json=PAYLOAD)

    connector = HttpJson(
        "https://cmdb.example/graph",
        headers={"Authorization": "Bearer t"},
        transport=httpx.MockTransport(handler),
    )
    assert len(run_pipeline(connector).graph.edges) == 1


def test_http_errors_surface():
    transport = httpx.MockTransport(lambda r: httpx.Response(503))
    with pytest.raises(httpx.HTTPStatusError):
        HttpJson("https://cmdb.example/graph", transport=transport).extract()
