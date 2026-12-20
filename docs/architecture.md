# Architecture

## The loop

Every strategy, from a fixed runbook to the agent team, plays the same game. A hidden world
evolves step by step. Every six steps the strategy sees noisy estimates, proposes a plan, and the
plan passes a policy gate before anything happens.

```mermaid
flowchart LR
  W[(Hidden world)] -- noisy readings --> B[Belief filter]
  B --> D{{Strategy decides}}
  D --> G[Policy gate]
  G -- needs a person --> A[Human approval]
  G -- allowed --> X[Execute]
  A --> X
  X --> W
```

This loop is a LangGraph graph (`runtime/mission.py`). Approval uses LangGraph's `interrupt`: the
run is checkpointed, waits for a person, and resumes from the same point.

## Decision team

```mermaid
flowchart LR
  R[Risk analyst] --> S[Simulation agent] --> P[Planner] --> V[Policy verifier]
  V -- denied, at most 2 revisions --> P
  V --> C[Arbiter, hybrid only] --> O((Plan))
```

| Agent | Tools | Output |
|---|---|---|
| Risk analyst | `get_situation`, `rank_risk`, `trace_cascade` | `RiskAssessment` |
| Simulation agent | `screen_interventions`, `simulate_plans`, and in the hybrid `run_optimizer` | `SimulationReport` |
| Planner | `simulate_plans`, `check_policy` | `PlanProposal` |
| Policy verifier | none, it is deterministic code | `Verdict` |

- **Structured outputs.** An agent finishes by calling a submit tool whose arguments are validated
  with Pydantic. Validation errors go back to the model. Tool choice is never forced, because
  recent Claude models reject it.
- **Independent verification.** The verifier's verdict comes from the policy engine, never from a
  language model, and its evidence comes from random numbers the other agents have not seen.
- **Arbitration.** The hybrid compares the planner's plan with every other candidate on 512 fresh
  rollouts. The planner's choice stands unless another plan is better by more than one standard
  error of the paired difference.
- **Failure.** If a model call fails, refuses or never gives valid output, the step falls back to a
  computed default, and the run records it under `agent_fallbacks`.

## Simulation model

Each edge has two independent couplings: `propagation` (the chance per step that a failed source
brings the target down) and `dependency` (the service the target loses while the source is out).
That is enough to make three domains behave differently:

| Environment | Character |
|---|---|
| Cybersecurity | Strong propagation. Compromised hosts keep serving, so availability hides the problem. |
| Supply chain | Strong dependency. Inventories delay the damage. |
| Infrastructure | Both, and load shifts to surviving replicas, which then fail more often. |

A node's failure probability in one step is `1 - exp(-h)`, where `h` adds its own hazard to the
pressure from failed neighbours, scaled by vulnerability, hardening and group load. Service is what
the node delivers itself, less what its dependencies fail to provide once its buffer is empty.

**Uncertainty** is one setting from 0 to 1. It controls missed and false detections, sensor
dropouts, sensors that stay dark for a whole decision, errors in estimated parameters and the share
of dependencies that are missing from the estimated graph (`SensorModel.from_uncertainty`).
Unannounced shocks change hazards during the mission.

**Loss** is what planners minimise and what missions are scored on:

```
loss = 0.5 * failed criticality + 0.5 * lost service + 0.15 * budget share spent
```

The first two terms are criticality-weighted averages over the mission. Planners add tail risk
(25% weight on CVaR90).

The parameters are illustrative. They are not calibrated to a real network.

## Policy and access

Rules live in `policy/rules/*.yaml`: a base set and one overlay per domain. Conditions are parsed
into a whitelist of comparisons and cannot call code. A rule that cannot be evaluated raises an
error instead of letting the plan through.

| Role | May |
|---|---|
| viewer | read runs |
| analyst | start runs, import systems, use the simulated approver |
| approver | approve or reject plans, read the audit trail |
| admin | everything, except approving a run they started |

## Reproducibility

- One seed drives named, independent random streams, so adding a draw in one component does not
  change another.
- World randomness is drawn before the mission starts. Strategies on the same seed differ only
  through their decisions.
- Each run has a digest of its full event trace without timings. `Verify replay` executes the
  mission again, replays human answers and compares digests.
- Digests are comparable on one machine. A different processor or BLAS build can change the last
  bits of floating-point results.
- Runs that used a language model are stored and can be watched again, but not re-executed
  identically.

## When something stops

- **Missions run in worker processes**, up to four by default (`ADIE_WORKERS`). One that dies is
  replaced, and its missions are executed again. A run that stops its worker twice is given up.
- **A restart loses nothing.** The configuration and every human answer are stored before anything
  acts on them. At the next start, open missions are executed again up to where they were, and the
  digest of the trace must match the one stored at the last pause. If the engine has changed since,
  the run is closed and says so. After three interrupted starts a run is given up, so that it cannot
  block the service.
- **Backups.** `adie backup FILE` copies the database while the server runs.
- **Health.** `/api/health` says that the process answers, `/api/ready` that the database accepts
  writes.

## Observability

- `/metrics` exposes Prometheus metrics: decision and tool latency, rollouts, tokens, cost, policy
  findings and approvals.
- Every run stores its event trace, with the measured latency of each tool call.
- Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to send every graph, agent and tool call to
  LangSmith.
- Logs are JSON on standard error.

## Limits

- One server, with several worker processes. Running it on several machines would need a shared
  database and a task queue.
- Missions decided by a language model cannot be resumed after a restart, because the model would
  not answer the same way. They are closed with that reason.
- Simulation cost grows with the square of the number of nodes. The interface stops at 80.
- Rollouts cannot price information, so optimisers never choose to inspect a node.
