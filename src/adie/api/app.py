"""REST API and event streams. Also serves the interface when it has been built."""

# No postponed annotations here: FastAPI could not resolve the ones that use local names.
import asyncio
import json
import mimetypes
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from adie import __version__
from adie.agents.providers import default_spec, get_reasoner
from adie.api.limits import BodyLimit, RateLimit
from adie.api.manager import RunError, RunManager
from adie.api.store import Store
from adie.audit.report import AuditReport, AuditRequest, run_audit
from adie.core.interventions import BASE_COST, DESCRIPTIONS
from adie.data.connectors import CsvText
from adie.data.pipeline import IngestResult, run_pipeline
from adie.environments import ENVIRONMENTS
from adie.observability import metrics
from adie.observability.logs import configure_logging, langsmith_enabled
from adie.policy.access import Permission, Principal, load_keyring
from adie.policy.engine import PolicyEngine, Rule
from adie.runtime.mission import MAX_SIZE, MissionConfig
from adie.strategies.registry import catalogue

MAX_BODY = 4_000_000
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self' data:; "
    "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
)


class RunRequest(MissionConfig):
    """Same as a mission configuration, with the server's reasoner as default."""

    reasoner: str = Field(default_factory=default_spec)


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    note: str = Field(default="", max_length=500)


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="Imported system", max_length=120)
    nodes_csv: str = Field(max_length=2_000_000)
    edges_csv: str = Field(max_length=2_000_000)


#: The same request always gives the same report, so recent ones are kept.
_cached_audit = lru_cache(maxsize=16)(
    lambda request: run_audit(AuditRequest.model_validate_json(request))
)


def create_app() -> FastAPI:
    configure_logging()
    keyring, demo = load_keyring()
    store = Store(os.environ.get("ADIE_DB", "var/adie.db"))
    runs = RunManager(store)
    limiter = RateLimit(int(os.environ.get("ADIE_RATE_LIMIT", "120")))
    results = Path(os.environ.get("ADIE_RESULTS", "results"))
    ui = Path(os.environ.get("ADIE_UI", "frontend/dist"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runs.warm_up()
        await run_in_threadpool(runs.recover)
        yield
        await run_in_threadpool(runs.close)
        store.close()

    app = FastAPI(
        title="Agentic Decision Intelligence Engine",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        metrics.HTTP_LATENCY.labels(
            request.method, getattr(route, "path", "unmatched"), str(response.status_code)
        ).observe(time.perf_counter() - start)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if not request.url.path.startswith("/api/docs"):  # that page loads its script elsewhere
            response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
        return response

    app.add_middleware(BodyLimit, limit=MAX_BODY)

    def authenticate(x_api_key: Annotated[str, Header()] = "") -> Principal:
        principal = keyring.authenticate(x_api_key)
        if principal is None:
            raise HTTPException(401, "missing or unknown API key")
        return principal

    def needs(permission: Permission) -> Any:
        def check(principal: Annotated[Principal, Depends(authenticate)]) -> Principal:
            if not principal.can(permission):
                raise HTTPException(403, f"role {principal.role} lacks {permission.value}")
            if permission is not Permission.READ and (wait := limiter.wait(principal.name)):
                seconds = str(max(1, round(wait)))
                raise HTTPException(429, "too many requests", {"Retry-After": seconds})
            return principal

        return Depends(check)

    Reader = Annotated[Principal, needs(Permission.READ)]

    def load(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id, events=True)
        if run is None:
            raise HTTPException(404, "no such run")
        return run

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """The process answers."""
        return {"status": "ok", "version": __version__}

    @app.get("/api/ready")
    def ready() -> dict[str, str]:
        """The service can do its work: the database accepts writes."""
        try:
            store.check()
        except Exception as exc:
            raise HTTPException(503, "the database does not accept writes") from exc
        return {"status": "ready"}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        """What the interface needs before anyone signs in."""
        reasoner = get_reasoner(default_spec())
        return {
            "version": __version__,
            "demo": demo,
            "reasoner": {
                "spec": reasoner.spec,
                "label": reasoner.label,
                "is_llm": reasoner.is_llm,
            },
            "langsmith": langsmith_enabled(),
            "max_size": MAX_SIZE,
            "min_size": MissionConfig.model_json_schema()["properties"]["size"]["minimum"],
            "environments": [
                {
                    "key": e.key,
                    "title": e.title,
                    "summary": e.summary,
                    "failed_term": e.failed_term,
                    "action_names": e.action_names,
                }
                for e in ENVIRONMENTS.values()
            ],
            "strategies": catalogue(),
            "actions": [
                {"type": k.value, "base_cost": BASE_COST[k], "description": v}
                for k, v in DESCRIPTIONS.items()
            ],
        }

    @app.get("/api/me")
    def me(principal: Reader) -> dict[str, str]:
        return {"name": principal.name, "role": principal.role}

    @app.get("/api/policies/{domain}")
    def policies(domain: str, _: Reader) -> list[Rule]:
        if domain not in (*ENVIRONMENTS, "custom"):
            raise HTTPException(404, "no such domain")
        return PolicyEngine.for_domain(domain).rules

    @app.post("/api/runs", status_code=202)
    async def create_run(
        request: RunRequest, principal: Annotated[Principal, needs(Permission.CREATE)]
    ) -> dict[str, str]:
        if request.auto_approve and not principal.can(Permission.AUTO_APPROVE):
            raise HTTPException(403, f"role {principal.role} cannot use the simulated approver")
        if request.reasoner not in ("surrogate", default_spec()):
            raise HTTPException(422, "this server does not offer that reasoner")
        config = MissionConfig(**request.model_dump())
        try:
            run_id = await run_in_threadpool(runs.submit, config, principal)
        except RunError as exc:
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        store.audit(principal.name, principal.role, "run.create", run_id, {"seed": config.seed})
        return {"id": run_id}

    @app.get("/api/runs")
    def list_runs(
        _: Reader, limit: Annotated[int, Query(ge=1, le=200)] = 50
    ) -> list[dict[str, Any]]:
        return store.list_runs(limit)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, _: Reader) -> dict[str, Any]:
        run = load(run_id)
        live = runs.status(run_id)
        if live:
            run["status"], run["events"] = live[0], list(live[1])
        return run

    @app.get("/api/runs/{run_id}/events")
    async def stream(
        run_id: str, request: Request, _: Reader, after: int = -1
    ) -> StreamingResponse:
        """Server-sent events from ``after`` (exclusive) until the run closes."""
        await run_in_threadpool(load, run_id)

        async def generate() -> AsyncIterator[str]:
            position, beat = after + 1, time.monotonic()
            while not await request.is_disconnected():
                live = runs.status(run_id)
                if live is None:
                    run = await run_in_threadpool(load, run_id)
                    for event in (run["events"] or [])[position:]:
                        yield _sse(event)
                    closing = {"type": "closed", "status": run["status"], "error": run["error"]}
                    yield _sse(closing | {"digest": run["digest"]})
                    return
                events = live[1]
                while position < len(events):
                    yield _sse(events[position])
                    position += 1
                    beat = time.monotonic()
                if time.monotonic() - beat > 15:
                    yield ": keep-alive\n\n"
                    beat = time.monotonic()
                await asyncio.sleep(0.04)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/runs/{run_id}/approval")
    def approve(
        run_id: str,
        request: ApprovalRequest,
        principal: Annotated[Principal, needs(Permission.APPROVE)],
    ) -> dict[str, str]:
        load(run_id)
        try:
            runs.decide(run_id, approved=request.approved, actor=principal, note=request.note)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"status": "running"}

    @app.post("/api/runs/{run_id}/replay")
    def replay(run_id: str, _: Annotated[Principal, needs(Permission.CREATE)]) -> dict[str, Any]:
        run = load(run_id)
        if run["status"] != "finished":
            raise HTTPException(409, "only finished runs can be replayed")
        try:
            return runs.replay(run)
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/ingest")
    def ingest(
        request: IngestRequest, principal: Annotated[Principal, needs(Permission.INGEST)]
    ) -> IngestResult:
        try:
            result = run_pipeline(CsvText(request.nodes_csv, request.edges_csv), name=request.name)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        store.audit(principal.name, principal.role, "data.ingest", None, {"name": request.name})
        return result

    auditing = Lock()

    @app.post("/api/audits")
    def create_audit(
        request: AuditRequest, principal: Annotated[Principal, needs(Permission.CREATE)]
    ) -> AuditReport:
        """Attack a simulated copy of the system and challenge its policy."""
        if not auditing.acquire(timeout=30):
            raise HTTPException(429, "another audit is running, try again shortly")
        try:
            report = _cached_audit(request.model_dump_json())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            auditing.release()
        store.audit(principal.name, principal.role, "system.audit", None, {"system": report.system})
        return report

    @app.get("/api/experiments")
    def experiments(_: Reader) -> list[dict[str, Any]]:
        """Stored studies, most recent first. Their numbers come from files, never from here."""
        found = []
        for manifest in results.glob("*/manifest.json"):
            summary = manifest.with_name("summary.json")
            if summary.exists():
                found.append(
                    {
                        "manifest": json.loads(manifest.read_text("utf-8")),
                        "summary": json.loads(summary.read_text("utf-8")),
                    }
                )
        return sorted(found, key=lambda x: x["manifest"]["finished_at"], reverse=True)

    @app.get("/api/audit")
    def audit(
        _: Annotated[Principal, needs(Permission.AUDIT)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[dict[str, Any]]:
        return store.audit_trail(limit)

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    if (ui / "index.html").exists():
        # Windows may map .js to text/plain in its registry, and browsers then refuse to run it.
        mimetypes.add_type("text/javascript", ".js")
        mimetypes.add_type("text/css", ".css")
        app.mount("/assets", StaticFiles(directory=ui / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def index(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(404)
            return FileResponse(ui / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
