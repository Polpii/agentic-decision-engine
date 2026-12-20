"""Prometheus metrics. Exposed by the API at ``/metrics``.

Missions run in other processes, so their metrics are read from the events they send.
"""

from typing import Any

from prometheus_client import Counter, Gauge, Histogram

_FAST = (0.001, 0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15, 60)

RUNS = Counter("adie_runs_total", "Missions by final status.", ["strategy", "status"])
AWAITING = Gauge("adie_runs_awaiting_approval", "Missions paused for a human decision.")
DECISION_LATENCY = Histogram(
    "adie_decision_seconds", "Time taken by a strategy to decide.", ["strategy"], buckets=_FAST
)
TOOL_LATENCY = Histogram(
    "adie_tool_seconds", "Time taken by an agent tool call.", ["tool"], buckets=_FAST
)
ROLLOUTS = Counter("adie_rollouts_total", "Monte Carlo rollouts simulated.", ["strategy"])
LLM_TOKENS = Counter("adie_llm_tokens_total", "Language model tokens.", ["strategy", "direction"])
LLM_COST = Counter("adie_llm_cost_usd_total", "Estimated language model cost.", ["strategy"])
POLICY_FINDINGS = Counter(
    "adie_policy_findings_total", "Findings on proposed plans.", ["rule", "effect"]
)
APPROVALS = Counter("adie_approvals_total", "Approval outcomes.", ["outcome"])
HTTP_LATENCY = Histogram(
    "adie_http_seconds", "API latency.", ["method", "route", "status"], buckets=_FAST
)


def observe(event: dict[str, Any], strategy: str) -> None:
    """Count what one mission event reports."""
    match event["type"]:
        case "proposal":
            DECISION_LATENCY.labels(strategy=strategy).observe(event["latency_ms"] / 1000)
            ROLLOUTS.labels(strategy=strategy).inc(event["rollouts"])
        case "tool_result":
            TOOL_LATENCY.labels(tool=event["tool"]).observe(event["latency_ms"] / 1000)
        case "policy_verdict":
            for finding in event["verdict"]["findings"]:
                POLICY_FINDINGS.labels(rule=finding["rule"], effect=finding["effect"]).inc()
        case "approval_decided":
            APPROVALS.labels(outcome="approved" if event["approved"] else "rejected").inc()
        case "run_finished":
            usage = event["metrics"]["usage"]
            LLM_TOKENS.labels(strategy, "input").inc(usage["input_tokens"])
            LLM_TOKENS.labels(strategy, "output").inc(usage["output_tokens"])
            LLM_COST.labels(strategy=strategy).inc(usage["cost_usd"])
