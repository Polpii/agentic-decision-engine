# ADIE: Agentic Decision Intelligence Engine

[![CI](https://github.com/Polpii/agentic-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Polpii/agentic-decision-engine/actions/workflows/ci.yml)

ADIE simulates failures that spread through interconnected systems and tests how well different
decision makers stop them: classical optimisers, single agents, agent teams and a hybrid of both.
It comes with an interface to watch every decision, and an experiment framework to compare
strategies over thousands of simulated missions.

![Failures spreading through a simulated cloud platform while the agents intervene](docs/images/mission.gif)

*One simulated mission on a 60-node cloud platform, 1.5 times faster. Red has failed, yellow is degraded,
dashed lines show where a failure can spread next.*

It runs offline and free of charge. By default the agents reason with a **surrogate**, a set of
fixed rules behind the same interface as a language model. Connect Claude or a local Ollama model to
use a real one.

## Findings at a glance

Each study fixed its plan and its pass marks before any result, and was judged once on seeds that
nothing else used. Negative results are reported as plainly as positive ones.

| Question | Answer | Evidence |
|---|---|---|
| Do hybrid agentic systems decide better than classical search? | **No.** The hybrid matches greedy Monte Carlo (−0.0008, 95% CI −0.0030 to +0.0014) and costs more. Tools matter more than the number of agents. | [3,600 missions](#result-of-the-main-study) |
| Would a better model help? | **Barely.** Near-ideal inference gains 0.007 ± 0.011. A perfect reader of incident reports gains about 0.004. | [Value study](docs/value-study.md) |
| What if the simulator misses a cause? | **Planning can become worse than doing nothing**, in all nine replicated conditions, and a systematic search fixes most of it **without a language model**. | [Figure below](#what-if-the-simulator-is-wrong) |
| Which simulator errors make planning worse than doing nothing? | **Those whose optimism about the chosen plans exceeds the gain the planner believes in**, an exact account that closes within 0.007 on eight systems. On 29 systems, errors that discourage acting never did on average; two of four marks met. | [Direction study](docs/direction.md), [exact account](docs/decomposition.md) |
| Do real failures pair beyond the nearest substation? | **Yes, often.** In 20,566 public power-grid outages, 42% of the pairs one minute to one hour apart, beyond chance, are three or more lines apart. Weather and power flow can both explain it. | [Real outages](docs/wrong-simulator.md) |
| Do hidden causes written blind by other agents leave room for an AI reader? | **No.** Knowing them exactly gains only 0.0008 (95% CI −0.0027 to +0.0043), and a search that learns them from 20 incidents does worse than ignoring them. | [24 blind systems](docs/meaningful-causes.md) |
| Can a search find worse attacks with fewer simulations? | **Yes, modestly.** It beats greedy, the two best singles and random pairs, using about 7% fewer simulations. | [Attacker study](docs/attacker.md) |

The whole argument, with methods and limits, is in the [technical report](docs/report.md).

## Quick start

You need Python 3.12 or later and Node 22.

```bash
git clone https://github.com/Polpii/agentic-decision-engine.git
cd agentic-decision-engine
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/adie serve                     # http://127.0.0.1:8000
```

Or, with Docker: `docker compose up --build`.

## What you can do

- **Run a mission.** Choose an environment (enterprise network, supply chain or cloud platform), set
  the network size, uncertainty and limits, and watch the cascade. Switch between the true state and
  what the agents believe.
- **Approve or reject plans.** Critical plans pause the mission until a person decides.
- **Inspect the reasoning.** Each decision shows its tool calls, simulations, policy checks and
  measured latency.
- **Audit the system.** Simulated attacks from every node show where failures spread, which
  protections help most, and whether a harmful plan can pass the policy. See
  [docs/audit.md](docs/audit.md).
- **Compare strategies** side by side on the same world, with the same luck.
- **Replay.** A seed reproduces a mission exactly, and the interface can prove it.
- **Import your own system** from CSV. Try the files in `examples/data`.

## Result of the main study

*Do hybrid agentic systems make more reliable decisions under uncertainty than classical or purely
model-based approaches?* The study ran 3,600 missions on worlds that were not used during
development. No language model took part, so it shows what the orchestration adds around a simple
reasoner, and **not** how well a language model decides.

| Strategy | Mean loss | Worst 10% | Worse than doing nothing | Rollouts per mission |
|---|--:|--:|--:|--:|
| No intervention | 0.308 | 0.449 | – | 0 |
| Runbook rules | 0.333 | 0.495 | 70% | 0 |
| Greedy Monte Carlo | 0.269 | 0.431 | 38% | 64K |
| Integer programming | 0.273 | 0.428 | 42% | 46K |
| Cross-entropy search | 0.270 | 0.434 | 37% | 84K |
| Reasoner alone | 0.335 | 0.497 | 69% | 0 |
| Single agent | 0.275 | 0.434 | 38% | 11K |
| Multi-agent team | 0.278 | 0.437 | 49% | 15K |
| **Hybrid** | **0.269** | **0.430** | **36%** | 110K |
| Clairvoyant reference | 0.244 | 0.413 | 23% | 66K |

- **The hybrid did not reliably beat good classical search.** Its loss matches greedy Monte Carlo
  (difference -0.0008, 95% interval -0.0030 to +0.0014) and cross-entropy search, with more
  computation.
- **It reliably beat** the reasoner alone, the multi-agent team, the runbook and no intervention.
  Against integer programming and the single agent, the evidence is mixed.
- **Simulation tools matter more than the number of agents.** The reasoner alone did worse than
  doing nothing. With tools, the same reasoner came close to the optimisers with a sixth of the
  rollouts of greedy search, and splitting the work between several agents did not help.
- **No strategy is safe.** Even the hybrid ended worse than doing nothing in 36% of missions, mostly
  because spending counts as a loss. Without the spending term it would be 9%.

![The Research page of the interface: mean loss per strategy with intervals, and each strategy against the hybrid](docs/images/research.png)

*The interface shows the study with its intervals, next to the missions that produced it.*

The method, its limits and the raw data are in [docs/research-protocol.md](docs/research-protocol.md)
and [results/uncertainty-study](results/uncertainty-study/report.md). Whether a language model changes
this picture is open. `experiments/llm-pilot.yaml` is ready to test it, at the cost of API calls.

## Would a better model help?

We measured the ceiling before training anything. With near-ideal inference, the same search gains
only 0.007 ± 0.011 over greedy Monte Carlo. A perfect reader of realistic incident reports gains about
0.004. A small open model that explains audits added nothing to sentences written by code. No model
was added to the product.
See [docs/value-study.md](docs/value-study.md).

## What if the simulator is wrong?

Real simulators always leave something out. In public records of a power grid, 42% of the pairs of
outages one minute to one hour apart, beyond chance, are three or more lines apart on the substation
graph. So we gave the
simulated world causes of failure that the planner does not know.

- When isolating a node overloads its neighbours and the planner does not know it, planning is **worse
  than doing nothing**.
- A systematic search over simple causes, fitted to twenty past incidents, repairs most of this
  **without a language model**.
- A pre-registered replication with three planners, three noise levels and two public IEEE grid
  topologies found the first result in all nine conditions. The search recovered about 90% of the
  loss, but not within the margin set in advance: on one system it often chose the wrong cause. See
  [docs/generality.md](docs/generality.md).
- On 29 systems, errors that discourage acting never made planning worse than doing nothing on
  average, but only 2 of 4 marks were met, and the audited optimism predicts harm no better than the
  true gain it contains ([docs/direction.md](docs/direction.md)). The search kept 80% of its repair
  for a cause outside its language, mostly by learning to stop isolating, and failed when past
  incidents contained no action ([docs/search-robustness.md](docs/search-robustness.md)).
- On six grid topologies where isolating matters, the search learned which isolations are dangerous
  and beat a planner that never isolates, also with operators who isolate in reaction to coming
  failures; it did not when the trigger of the overload lay outside its language
  ([docs/isolation-repair.md](docs/isolation-repair.md), 2 of 3 marks met).
- An exact account (the performance-difference lemma, measured with a twin of the true world) closes
  on eight systems to within 0.007 of mission loss: planning lost to doing nothing only where the
  simulator's optimism about the chosen plans exceeded the gain it believed in
  ([docs/decomposition.md](docs/decomposition.md), not registered in advance).
- Averaging over plausible causes or gating plans against them did as well as the search, and no
  better ([docs/baselines.md](docs/baselines.md), not registered in advance).
- In a world with a quasi-static DC power flow, islanding and line trips, the topological planner did
  not do worse than nothing, and its simulator was, in estimate, pessimistic about the physics. A
  planner that knows the physics served up to a fifth more of the unserved demand. Neither result is
  significant over six grids, and that world's physics changes what is served, not what fails
  ([docs/power-grids.md](docs/power-grids.md), not registered in advance). A first, flawed power-flow
  study is withdrawn ([docs/physical-grids.md](docs/physical-grids.md)).
- When line trips damage the buses they connect, so that the physics changes what fails and what the
  planner does, the topological planner was not detectably worse than doing nothing, but it isolated
  rarely. A planner that knows the flows served more demand on every grid, about twice as much extra
  demand with feedback; no comparison survives correction over six grids
  ([docs/feedback-grids.md](docs/feedback-grids.md), not registered in advance).
- A self-check that compares the planner's forecasts with what follows each decision, where its plan
  acts against where it does not, needs no twin. It moved mainly for the self-inflicted overload, but
  tracked optimism no better than the plain forecast error, and it is blind, as the account predicts, to errors about what would happen
  without acting. Stopping isolation when it fired lowered that harm, not significantly, and too late to avoid it
  ([docs/self-check.md](docs/self-check.md), not registered in advance).
- Acting on the self-check after a cautious first decision helps against the error it can see. A
  planner that isolates one component, then stops once the check exceeds the gain it believed in (no
  tuned threshold), lowered the harm of the self-inflicted overload by about 60% where it arose
  (Holm p = 0.012 over 32 systems), but removed only a tenth of the harm of the phantom links, and costs
  13–34% of the value of planning where isolating matters and nothing harmful is hidden
  ([docs/cautious.md](docs/cautious.md), not registered in advance).
- But the check's stops are no better than random ones. On new worlds the probe replicated, yet
  random stops at its own rate in each condition did as well in every condition (planned comparisons,
  Holm 1.0, 1.0 and 0.49). A fixed price on isolating, which reads nothing, did at least as well against both harmful errors
  (compared after the run): the higher of two prices removed the harm of the overload where it arose,
  at the probe's cost with no error and a higher one with a phantom storm. The check did not tell the
  planner when to stop
  ([docs/blind-caution.md](docs/blind-caution.md), not registered in advance).
- The two harmful errors do harm in different ways. The self-inflicted overload cancels the protection
  the planner pays for. The phantom links make it pay more than the protection is worth, a harm that
  disappears if spending weighs half as much in the loss
  ([docs/harm-parts.md](docs/harm-parts.md), not registered in advance).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/wrong-simulator-dark.svg">
  <img alt="As the hidden overload gets stronger, a planner that trusts the map loses more than one that does nothing, while a systematic search stays close to a planner that knows the cause" src="docs/images/wrong-simulator-light.svg">
</picture>

The plan was written before the results, and each part was judged once on reserved seeds. See
[docs/wrong-simulator.md](docs/wrong-simulator.md). The figure is drawn from the committed results by
`python research/figures.py`.

## Finding the worst attack with few simulations

The audit needs the pair of entry points whose attack does the most damage. Measuring every pair
is costly, so we tested a budgeted search. It proposes pairs whose entry points reach *different*
critical nodes, then gives more simulations to the best ones in rounds. At the same tight budget,
on 40 reserved systems:

| Against | Extra damage found | 95% interval |
|---|--:|--:|
| Two best single entry points | +0.0069 | +0.0023 to +0.0122 |
| Greedy search | +0.0037 | +0.0007 to +0.0073 |
| Random pairs | +0.0757 | +0.0582 to +0.0949 |

It wins while simulating less. The win is modest: on most systems every good method finds the same
pair, and with a larger budget greedy catches up. See [docs/attacker.md](docs/attacker.md).

## How it works

![A failure spreads from part to part on the left; the engine isolates one bridge and the right side of the network stays healthy](docs/images/cascade.svg)

*A failure spreads from part to part. The engine isolates one bridge, and the right side never fails.
Every decision like this one is tested in simulation first.*

```mermaid
flowchart LR
  D[Connectors and ETL] --> G[System graph]
  G --> M[Monte Carlo engine]
  M --> C[Classical optimisers]
  M --> T[Agent tools]
  T --> A[Agents on LangGraph]
  C --> H[Hybrid arbiter]
  A --> H
  H --> P[Policy gate and human approval]
  P --> W[Simulated world]
  W --> G
```

Language models never do the arithmetic and never have the last word. Agents call computational
tools, and deterministic policy rules decide what may execute. See
[docs/architecture.md](docs/architecture.md).

| Folder | Content |
|---|---|
| `src/adie/core` | Graph model, cascade dynamics, Monte Carlo, hidden world, belief filter |
| `src/adie/environments` | The three simulated domains |
| `src/adie/strategies` | Classical and agentic strategies |
| `src/adie/agents` | LangGraph agents, tools, prompts, model providers, offline surrogate |
| `src/adie/policy` | Policy rules in YAML, their engine, access control |
| `src/adie/audit` | Simulated attacks, best protections, policy challenge |
| `src/adie/training` | Worlds consistent with the sensors, labelled decisions for training a model |
| `src/adie/runtime` | The mission loop with approval |
| `src/adie/data` | CSV, JSON, SQLite and HTTP connectors, ETL with a quality report |
| `src/adie/experiments`, `src/adie/evals` | Studies, statistics, agent evaluation set |
| `src/adie/api`, `frontend` | REST API with event streams, interface in React |

## Command line

```bash
adie run --environment supply_chain --strategy hybrid --seed 7
adie experiment experiments/uncertainty-study.yaml   # several minutes on 8 workers
adie eval                                            # agent regression check
adie audit                                           # simulated attacks on all environments
adie ingest --nodes examples/data/power_nodes.csv --edges examples/data/power_edges.csv
```

The API documentation is at `/api/docs` once the server runs.

## Use a real language model

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=...
export ADIE_REASONER=anthropic:claude-opus-5-5
adie serve
```

For a free local model, install `.[ollama]` and set `ADIE_REASONER=ollama:<model>`. For a model on
your own graphics cards, behind vLLM or any server that speaks the OpenAI protocol, install
`.[openai]`, set `ADIE_OPENAI_URL` and use `openai:<model>`. The interface then
reports measured tokens, and an estimated cost when the price is known. Other settings are in
`.env.example`.

## Before you expose it

Without configuration the server runs in demo mode with public keys and listens on your machine
only. Set `ADIE_API_KEYS` to use your own keys. For HTTPS, set `ADIE_DOMAIN` and run
`docker compose --profile https up`: Caddy obtains and renews the certificate. Nobody can approve a plan from a run they started.

Open missions, with the answers people gave, survive a restart or a crash. Back up with
`adie backup FILE`. What is protected, and what you must add yourself, is in
[SECURITY.md](SECURITY.md).

## Tests

```bash
pytest -n auto        # unit, integration and agent regression tests
npm --prefix frontend test

pip install -e ".[browser]" && playwright install chromium
ADIE_BROWSER_URL=http://127.0.0.1:8000 pytest tests/browser   # needs a running server
```

CI runs these on every pull request, with a scan for known vulnerabilities. It also builds the Docker
image, starts it, restarts it during a mission, puts twelve people on it at once and uses the
interface in a browser.
Pushes to `main` publish the image.

## License

MIT, see [LICENSE](LICENSE).
