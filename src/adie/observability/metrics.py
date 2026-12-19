"""Prometheus metrics. Exposed by the API at ``/metrics``."""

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
