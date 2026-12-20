from __future__ import annotations

import json
import mimetypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adie.api.app import create_app

ANALYST = {"X-API-Key": "demo-analyst"}
APPROVER = {"X-API-Key": "demo-approver"}
VIEWER = {"X-API-Key": "demo-viewer"}
SMALL = {"size": 18, "steps": 12, "seed": 3, "strategy": "greedy_mc"}
EXAMPLES = Path(__file__).parents[2] / "examples" / "data"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ADIE_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("ADIE_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("ADIE_UI", str(tmp_path / "no-ui"))
    monkeypatch.delenv("ADIE_API_KEYS", raising=False)
    monkeypatch.delenv("ADIE_REASONER", raising=False)
    with TestClient(create_app()) as c:
        yield c


def start(client, **overrides) -> str:
    body = {**SMALL, "auto_approve": True, **overrides}
    response = client.post("/api/runs", json=body, headers=ANALYST)
    assert response.status_code == 202, response.text
    return response.json()["id"]


def wait(client, run_id, *statuses) -> dict:
    deadline = time.time() + 30
    while time.time() < deadline:
        run = client.get(f"/api/runs/{run_id}", headers=VIEWER).json()
        if run["status"] in (statuses or ("finished", "failed")):
            return run
        time.sleep(0.02)
    raise AssertionError(f"run stuck in {run['status']}: {run['error']}")


def pausing_run(client) -> str:
    """A budget this small makes every sizeable plan need approval."""
    for seed in range(20):
        config = {"total_budget": 12}
        run_id = start(client, auto_approve=False, seed=seed, constraints=config)
        if wait(client, run_id, "finished", "awaiting_approval")["status"] != "finished":
            return run_id
    raise AssertionError("no run asked for approval")


def test_run_lifecycle_and_stream(client):
    run_id = start(client)
    run = wait(client, run_id)
    assert run["status"] == "finished"
    assert run["metrics"]["decisions"] == 2
    with client.stream("GET", f"/api/runs/{run_id}/events", headers=VIEWER) as response:
        lines = [x for x in response.iter_lines() if x.startswith("data: ")]
    streamed = [json.loads(x.removeprefix("data: ")) for x in lines]
    assert streamed[:-1] == run["events"]
    assert streamed[-1]["type"] == "closed"
    assert streamed[-1]["digest"] == run["digest"]
    assert client.get("/api/runs", headers=VIEWER).json()[0]["id"] == run_id


def test_replay_reproduces_the_trace(client):
    run_id = start(client, strategy="hybrid")
    wait(client, run_id)
    replay = client.post(f"/api/runs/{run_id}/replay", headers=ANALYST).json()
    assert replay["identical"] is True


def test_human_approval_flow(client):
    run_id = pausing_run(client)
    url = f"/api/runs/{run_id}/approval"
    assert client.post(url, json={"approved": True}, headers=ANALYST).status_code == 403
    assert client.post(url, json={"approved": True}, headers=VIEWER).status_code == 403
    answer = {"approved": False, "note": "not now"}
    assert client.post(url, json=answer, headers=APPROVER).status_code == 200
    while wait(client, run_id, "finished", "awaiting_approval")["status"] != "finished":
        client.post(url, json={"approved": True}, headers=APPROVER)
    assert client.post(url, json=answer, headers=APPROVER).status_code == 409
    trail = client.get("/api/audit", headers=APPROVER).json()
    rejection = next(a for a in trail if a["action"] == "plan.reject")
    assert (rejection["actor"], rejection["run_id"]) == ("demo-approver", run_id)
    assert rejection["detail"]["note"] == "not now"
    replay = client.post(f"/api/runs/{run_id}/replay", headers=ANALYST).json()
    assert replay["identical"], "human answers are part of the replay"


def test_simultaneous_answers_count_once(client):
    run_id = pausing_run(client)
    url = f"/api/runs/{run_id}/approval"
    before = len(client.get("/api/audit", headers=APPROVER).json())
    with ThreadPoolExecutor(6) as pool:
        codes = list(
            pool.map(
                lambda _: client.post(url, json={"approved": False}, headers=APPROVER).status_code,
                range(6),
            )
        )
    decided = [
        a
        for a in client.get("/api/audit", headers=APPROVER).json()
        if a["action"] == "plan.reject" and a["run_id"] == run_id
    ]
    events = client.get(f"/api/runs/{run_id}", headers=VIEWER).json()["events"]
    asked = sum(e["type"] == "approval_required" for e in events)
    assert before > 0
    assert codes.count(200) == len(decided) <= asked


def test_nobody_approves_their_own_run(tmp_path, monkeypatch):
    monkeypatch.setenv("ADIE_DB", str(tmp_path / "admin.db"))
    monkeypatch.setenv("ADIE_API_KEYS", "root:admin:k1")
    with TestClient(create_app(), headers={"X-API-Key": "k1"}) as client:
        for seed in range(20):
            body = {**SMALL, "seed": seed, "constraints": {"total_budget": 12}}
            run_id = client.post("/api/runs", json=body).json()["id"]
            deadline = time.time() + 30
            while time.time() < deadline:
                status = client.get(f"/api/runs/{run_id}").json()["status"]
                if status != "running":
                    break
                time.sleep(0.02)
            if status == "awaiting_approval":
                break
        response = client.post(f"/api/runs/{run_id}/approval", json={"approved": True})
        assert response.status_code == 403
        assert "cannot approve" in response.json()["detail"]
        assert client.get("/api/meta").json()["demo"] is False


@pytest.mark.parametrize(
    ("method", "path", "headers", "status"),
    [
        ("GET", "/api/runs", {}, 401),
        ("GET", "/api/runs", {"X-API-Key": "wrong"}, 401),
        ("POST", "/api/runs", VIEWER, 403),
        ("GET", "/api/audit", ANALYST, 403),
        ("GET", "/api/runs/nope", VIEWER, 404),
        ("GET", "/api/policies/mars", VIEWER, 404),
    ],
)
def test_access_control(client, method, path, headers, status):
    body = {"json": SMALL} if method == "POST" else {}
    assert client.request(method, path, headers=headers, **body).status_code == status


@pytest.mark.parametrize(
    "bad", [{"size": 500}, {"strategy": "x"}, {"reasoner": "anthropic:claude-opus-5-5"}]
)
def test_bad_requests_are_refused(client, bad):
    response = client.post("/api/runs", json={**SMALL, **bad}, headers=ANALYST)
    assert response.status_code == 422


def test_import_then_run(client):
    body = {
        "name": "City grid",
        "nodes_csv": (EXAMPLES / "power_nodes.csv").read_text("utf-8"),
        "edges_csv": (EXAMPLES / "power_edges.csv").read_text("utf-8"),
    }
    result = client.post("/api/ingest", json=body, headers=ANALYST).json()
    assert result["report"]["nodes_loaded"] == 12
    run_id = start(client, graph=result["graph"], initial_failures=["line-1"])
    assert wait(client, run_id)["status"] == "finished"
    body["nodes_csv"] = "id\n"
    assert client.post("/api/ingest", json=body, headers=ANALYST).status_code == 422


def test_meta_and_metrics(client):
    meta = client.get("/api/meta").json()
    assert meta["demo"] is True
    assert meta["reasoner"]["is_llm"] is False
    assert len(meta["environments"]) == 3
    wait(client, start(client))
    text = client.get("/metrics").text
    assert "adie_decision_seconds_count" in text
    assert 'adie_runs_total{status="finished",strategy="greedy_mc"}' in text


def test_interface_is_served_with_browser_safe_types(tmp_path, monkeypatch):
    mimetypes.add_type("text/plain", ".js")  # what some Windows registries say
    (tmp_path / "ui" / "assets").mkdir(parents=True)
    (tmp_path / "ui" / "index.html").write_text("<!doctype html>")
    (tmp_path / "ui" / "assets" / "app.js").write_text("1")
    monkeypatch.setenv("ADIE_UI", str(tmp_path / "ui"))
    monkeypatch.setenv("ADIE_DB", str(tmp_path / "ui.db"))
    with TestClient(create_app()) as client:
        script = client.get("/assets/app.js")
        assert script.headers["content-type"].startswith("text/javascript")
        assert client.get("/anything").text == "<!doctype html>"
        assert client.get("/api/unknown").status_code == 404
        assert client.get("/../pyproject.toml").text == "<!doctype html>"


def test_audit_is_permissioned_cached_and_logged(client):
    body = {"size": 16, "seed": 3, "steps": 8, "n_sims": 64}
    assert client.post("/api/audits", json=body, headers=VIEWER).status_code == 403
    first = client.post("/api/audits", json=body, headers=ANALYST)
    assert first.status_code == 200, first.text
    assert len(first.json()["reach"]) == 16
    assert client.post("/api/audits", json=body, headers=ANALYST).json() == first.json()
    trail = client.get("/api/audit", headers=APPROVER).json()
    assert [e["action"] for e in trail].count("system.audit") == 2


def test_audit_rejects_unknown_systems_and_excessive_work(client):
    for bad in ({"environment": "nowhere"}, {"n_sims": 10**6}, {"size": 500}):
        assert client.post("/api/audits", json=bad, headers=ANALYST).status_code == 422


def test_large_bodies_are_refused_even_without_a_declared_size(client):
    def chunks():
        for _ in range(50):
            yield b" " * 100_000

    for body in (b" " * 5_000_000, chunks()):
        response = client.post("/api/ingest", content=body, headers=ANALYST)
        assert response.status_code == 413


def test_frequent_requests_are_slowed_down(tmp_path, monkeypatch):
    monkeypatch.setenv("ADIE_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("ADIE_RATE_LIMIT", "3")
    with TestClient(create_app()) as c:
        bad = {"size": 1}
        codes = [c.post("/api/runs", json=bad, headers=ANALYST).status_code for _ in range(4)]
        assert codes == [422, 422, 422, 429]
        refused = c.post("/api/runs", json=bad, headers=ANALYST)
        assert 1 <= int(refused.headers["retry-after"]) <= 20
        assert c.get("/api/runs", headers=ANALYST).status_code == 200  # reading stays possible


def test_readiness_follows_the_database(client, monkeypatch):
    assert client.get("/api/ready").json() == {"status": "ready"}

    def broken(self):
        raise OSError("disk full")

    monkeypatch.setattr("adie.api.store.Store.check", broken)
    response = client.get("/api/ready")
    assert response.status_code == 503
    assert "disk" not in response.text
    assert client.get("/api/health").status_code == 200


def test_pages_may_only_run_their_own_scripts(client):
    policy = client.get("/api/health").headers["content-security-policy"]
    assert "default-src 'self'" in policy
    assert "script-src" not in policy
