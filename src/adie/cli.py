"""Command line: run missions, experiments, agent evaluations, imports and the API server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from adie.agents.providers import default_spec, get_reasoner
from adie.runtime.mission import MissionConfig, run_mission
from adie.strategies.registry import AGENTIC

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


@app.command()
def run(
    environment: str = "cybersecurity",
    strategy: str = "hybrid",
    seed: int = 7,
    size: int = 32,
    uncertainty: float = 0.4,
    reasoner: Annotated[str, typer.Option(help="surrogate or provider:model")] = "",
    events: Annotated[Path | None, typer.Option(help="Write the event trace here.")] = None,
) -> None:
    """Run one mission with the simulated approver and print its metrics."""
    mission = run_mission(
        MissionConfig(
            environment=environment,
            strategy=strategy,
            seed=seed,
            size=size,
            uncertainty=uncertainty,
            reasoner=reasoner or default_spec(),
        )
    )
    assert mission.result is not None
    typer.echo(mission.result.model_dump_json(indent=2))
    typer.echo(f"trace digest {mission.digest()}", err=True)
    if events:
        events.write_text(json.dumps(mission.events, indent=1), "utf-8")


@app.command()
def experiment(
    design: Path,
    out: Annotated[Path, typer.Option(help="Parent folder of the results.")] = Path("results"),
    workers: Annotated[int, typer.Option(help="0: half of the processors.")] = 0,
) -> None:
    """Run an experiment design and write raw runs, statistics and a report."""
    from adie.experiments.runner import load_design, run_experiment

    plan = load_design(design)
    if get_reasoner(plan.reasoner).is_llm:
        typer.confirm(f"This calls {plan.reasoner} many times. Continue?", abort=True)

    def progress(done: int, total: int) -> None:
        if done == total or done % max(1, total // 10) == 0:
            typer.echo(f"{done}/{total} worlds", err=True)

    run_experiment(plan, out / plan.name, workers=workers or None, progress=progress)
    typer.echo((out / plan.name / "report.md").read_text("utf-8"))


@app.command()
def analyse(folder: Path) -> None:
    """Recompute statistics and report from an existing runs.csv."""
    from adie.experiments.runner import analyse as recompute

    recompute(folder)
    typer.echo(f"updated {folder / 'summary.json'} and {folder / 'report.md'}")


@app.command("eval")
def evaluate(
    reasoner: str = "",
    update_baseline: Annotated[bool, typer.Option(help="Accept the current scores.")] = False,
) -> None:
    """Grade the agents on the evaluation dataset. Exits with 1 on a regression."""
    from adie.evals import runner

    spec = reasoner or default_spec()
    grades = runner.evaluate(list(AGENTIC), spec)
    card = runner.scorecard(grades)
    for g in grades:
        failed = [n for n, ok in g.checks.items() if not ok]
        typer.echo(
            f"{'pass' if g.passed else 'FAIL'}  {g.strategy:13} {g.case:18} "
            f"gain {g.gain:+.4f}  {', '.join(failed)}"
        )
    typer.echo(json.dumps(card, indent=2))
    if spec != "surrogate":
        typer.echo("The stored baseline belongs to the surrogate, so no comparison is made.")
        return
    if update_baseline:
        runner.BASELINE.write_text(json.dumps(card, indent=2) + "\n", "utf-8", newline="\n")
        return
    problems = runner.regressions(card, runner.load_baseline())
    for p in problems:
        typer.echo(f"regression: {p}", err=True)
    if problems:
        raise typer.Exit(1)


@app.command()
def audit(
    environment: Annotated[str, typer.Option(help="One environment, or all.")] = "all",
    size: int = 32,
    seed: int = 7,
    system: Annotated[Path | None, typer.Option(help="System JSON written by ingest.")] = None,
    out: Annotated[Path | None, typer.Option(help="Write the full reports as JSON.")] = None,
) -> None:
    """Attack a simulated copy of a system and its policy. Exits with 1 if policy is bypassed."""
    from adie.audit import run_audit
    from adie.audit.report import AuditRequest
    from adie.core.model import SystemGraph
    from adie.environments import ENVIRONMENTS

    if system:
        graph = SystemGraph.model_validate_json(system.read_text("utf-8"))
        requests = [AuditRequest(graph=graph, seed=seed)]
    else:
        names = list(ENVIRONMENTS) if environment == "all" else [environment]
        requests = [AuditRequest(environment=n, size=size, seed=seed) for n in names]
    reports = [run_audit(r) for r in requests]
    for report in reports:
        typer.echo(f"\n{report.system}")
        for finding in report.findings:
            typer.echo(f"  {finding.severity:6}  {finding.text}")
    if out:
        content = [r.model_dump(mode="json") for r in reports]
        out.write_text(json.dumps(content, indent=1) + "\n", "utf-8")
    if any(r.policy.breached for r in reports):
        raise typer.Exit(1)


@app.command()
def ingest(
    nodes: Annotated[Path | None, typer.Option(help="CSV of nodes.")] = None,
    edges: Annotated[Path | None, typer.Option(help="CSV of links.")] = None,
    json_file: Annotated[Path | None, typer.Option("--json")] = None,
    sqlite: Annotated[Path | None, typer.Option(help="Database with nodes and edges.")] = None,
    url: Annotated[str, typer.Option(help="REST endpoint returning nodes and edges.")] = "",
    out: Annotated[Path | None, typer.Option(help="Write the system as JSON.")] = None,
) -> None:
    """Import a system from CSV, JSON, SQLite or HTTP and print its quality report."""
    from adie.data.connectors import Connector, CsvFiles, HttpJson, JsonFile, SqliteTables
    from adie.data.pipeline import run_pipeline

    connector: Connector
    if nodes and edges:
        connector = CsvFiles(nodes, edges)
    elif json_file:
        connector = JsonFile(json_file)
    elif sqlite:
        connector = SqliteTables(sqlite)
    elif url:
        connector = HttpJson(url)
    else:
        raise typer.BadParameter("give --nodes with --edges, or --json, --sqlite or --url")
    result = run_pipeline(connector)
    typer.echo(result.report.model_dump_json(indent=2))
    if out:
        out.write_text(result.graph.model_dump_json(indent=1), "utf-8")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the API, and the interface if it has been built."""
    import uvicorn

    uvicorn.run("adie.api.app:create_app", factory=True, host=host, port=port)


@app.command()
def backup(
    target: Path,
    database: Annotated[Path, typer.Option(help="Database to copy.")] = Path("var/adie.db"),
) -> None:
    """Copy the database to TARGET. Safe while the server runs."""
    from adie.api.store import Store

    if not database.exists():
        raise typer.BadParameter(f"{database} does not exist")
    if target.exists():
        raise typer.BadParameter(f"{target} already exists")
    store = Store(database)
    store.backup(target)
    store.close()
    typer.echo(f"copied {database} to {target}")


if __name__ == "__main__":
    app()
