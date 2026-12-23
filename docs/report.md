# Search before models: what agents add to decisions about cascading failures

*Technical report, December 2026. Code, data and every run: this repository.*

## Abstract

We built ADIE, an engine that simulates failures spreading through connected systems (enterprise
networks, supply chains, cloud platforms) and lets classical optimisers, language-model agents and
hybrids of both try to stop them under uncertainty, behind a policy gate and human approval. Using
it, we ran six studies. Each fixed its plan and pass marks before any result and was judged once on
seeds used nowhere else. The results point one way. **When the world carries no meaning a reader
could use, a well-designed search does what agents were expected to do.** A hybrid agentic system
matched greedy Monte Carlo but did not beat it, at a higher cost. Near-ideal inference raised the
ceiling for a better model by only 0.007 ± 0.011. When the simulator missed a cause of failures,
planning could end worse than doing nothing. A search over 160 to 178 simple causes, fitted to twenty
past incidents, repaired most of this without a language model. Public records of 20,566
power-grid outages show that real failures do leave the map. Finally, a budgeted search found more
damaging attacks than greedy search while running fewer simulations. Last, 24 systems whose hidden
causes were written in words by agents that never saw the code left no room for a reader: knowing
the causes exactly gained 0.0008. We argue that work showing
language models correcting simulators or planning under uncertainty should report such a search as a
baseline. We also describe what a fair test of their remaining advantage, knowing what things are,
would require.

## 1. Question

Agentic systems are proposed for operational decisions: which server to isolate, which supplier to
replace, which line to reinforce. Such decisions are made under uncertainty, with a simulator that is
never quite right. We asked three questions:

1. Do hybrid agentic systems decide more reliably than classical or model-only approaches?
2. How much could a better model gain, measured before training one?
3. When the simulator is wrong, what does it cost, and who repairs it: classical learning or a model?

## 2. The system

| Part | What it does |
|---|---|
| World | A directed graph whose links carry two separate couplings: the chance of spreading a failure, and the share of service lost when the source delivers nothing. Hidden state, noisy sensors and shocks. |
| Belief | A filter estimates what has failed from what the sensors show. |
| Monte Carlo | Batched rollouts with common random numbers, so plans are compared on the same luck. |
| Strategies | Runbook rules, greedy Monte Carlo, integer programming, cross-entropy search, a reasoner alone, a single agent, a multi-agent team, a hybrid with a computed arbiter, and a clairvoyant reference. |
| Agents | LangGraph agents that call simulation tools. They never do the arithmetic and never have the last word. |
| Policy | Deterministic rules decide what may run; critical plans wait for a person. |
| Audit | Simulated attacks from every node, best protections, and a search for harmful plans that pass the policy. |

The engine runs as a service. Missions run in worker processes and survive a crash or restart. It
has keys with roles, rate limits, HTTPS through a reverse proxy, and CI that scans for known
vulnerabilities and puts the container under load.

## 3. Method common to all studies

- **Plans before results.** Arms, measures and pass marks are written and committed before the run
  that decides them. Changes after a look at the data are marked as such.
- **Reserved seeds.** Development, tuning and training use their own seed ranges. Each judgement uses
  a range that nothing else touches, and is run once.
- **Paired comparisons.** All arms meet the same worlds with the same random numbers. Differences are
  reported with 95% intervals. Holm correction is applied where several tests share a question.
- **Negative results are results.** A role that fails its mark is not built, and the report says so.

## 4. Results

### 4.1 Hybrid agents against classical search

3,600 missions on unseen worlds (3 environments, 3 uncertainty levels, 40 seeds, 10 strategies). The
agents used an offline rule-based reasoner, so this measures the orchestration, not a language model.

- The hybrid's loss (0.269) matched greedy Monte Carlo: difference −0.0008, 95% interval −0.0030 to
  +0.0014. It needed more computation.
- The reasoner alone did worse than doing nothing (0.335 against 0.308). Given simulation tools, the
  same reasoner came within 0.006 of greedy search using a sixth of its rollouts. Splitting the work
  among several agents did not help.
- No strategy was safe. Even the hybrid ended worse than doing nothing in 36% of missions.

### 4.2 The ceiling for a better model

| Source of advantage | Gain in loss |
|---|--:|
| Near-ideal inference with the same search | 0.007 ± 0.011 |
| A perfect reader of realistic incident reports | 0.004 ± 0.002 |
| Two questions to the operator before each decision | 0.002 ± 0.004 (failed its mark, not built) |

A 4-billion-parameter open model asked to explain audit findings failed both marks. Up to one in nine of
its findings had a fault that code could count, where a template filled by code has none.

### 4.3 When the simulator is wrong

We gave the world causes of failure that the planner's simulator lacks: groups struck together
(*storm*), unmapped links (*remote*), and neighbours overloaded when a node is isolated (*rebound*).
1,200 missions per arm and judgement.

- **Being wrong about the side effects of one's own actions costs most.** With *rebound*, a planner
  that trusts its map ends worse than doing nothing: by 0.039 ± 0.018 at medium strength and
  0.063 ± 0.022 at high strength.
- **Learning with the wrong causes can hurt.** Fitting failure rates to incidents without the true
  cause made *rebound* worse than not learning at all.
- **A search repairs most of it without a model.** A learner choosing among the three known families
  recognised *rebound* in 345 of 360 worlds. A search over 160 to 178 simple causes, judged on
  held-out incidents and told no family, left a reliable gap to a planner that knows the cause in
  only one of nine cases, unmapped links at high strength (0.047 ± 0.016). Those links join nodes at
  random, so no knowledge of what the nodes are could have suggested them.
- **The first result holds across planners, noise and real topologies; the repair less so.** A
  pre-registered replication with three planners, three noise levels and the IEEE 39- and 57-bus
  topologies found trusting the map worse than doing nothing in all nine conditions (0.082 to 0.107)
  and on each grid alone. The search recovered about 90% of the loss but missed its pre-set margin
  of 0.010 in eight of nine conditions, because on the enterprise network it often chose a group
  cause instead of the overload. See [generality.md](generality.md).

![Extra loss as the hidden overload gets stronger](images/wrong-simulator-light.svg)

### 4.4 Real outages pair beyond the nearest substation

20,566 automatic outages of transmission lines operated by the Bonneville Power Administration,
1999 to 2025. Chance was removed by shifting records to other years at the same season.

| Outages of two different lines | Pairs beyond chance with no common substation |
|---|--:|
| Within the same minute | 24% |
| One minute to one hour apart | 76% |
| The same, without the 1% of days with most outages | 66% |

A simulator that spreads failures only to lines sharing a substation cannot produce these pairs;
power-flow redistribution and common causes such as weather can, and the records do not separate them.
Measured on the substation graph, 42% of the pairs one minute to one hour apart are three or more lines
apart or unconnected (see [wrong-simulator.md](wrong-simulator.md)). Substations are read from line
names, so a shared one can be missed.

### 4.5 Finding the worst attack with few simulations

At a budget of 80 rollouts per node, on 40 reserved systems, a search that proposes pairs of entry
points reaching *different* critical nodes, then concentrates simulations on the best in rounds,
found more damage than the two best single entry points (+0.0069, 95% interval +0.0023 to +0.0122),
greedy search (+0.0037, +0.0007 to +0.0073) and random pairs (+0.0757). It used about 7% fewer
rollouts. The effect is concentrated: on most systems every good method finds the same pair, and at
larger budgets greedy catches up.

### 4.6 Hidden causes written by others

Six fresh agents, given only the brief, wrote 24 systems (586 parts) and 122 hidden causes with a
meaning: a shared river, a shared software agent, a shared union. Their words were turned into
hazards by a table fixed in advance, and 240 worlds were judged once.

| Arm | Extra loss above a planner that knows the causes | 95% interval |
|---|--:|--:|
| Doing nothing | +0.0313 | +0.0219 to +0.0407 |
| Ignoring the causes | +0.0008 | −0.0027 to +0.0043 |
| Learning them with the search | +0.0053 | +0.0012 to +0.0095 |

Knowing the causes would hardly change a decision, so a reader, however good, has almost nothing to
win. Learning them from twenty incidents made decisions worse. Exploratory runs found the same with
every hazard three times stronger.

## 5. Related work

- **Language models judging simulators.** Hwang et al. (2026), *SIRIS: Can LLMs Tell When Simulation
  Errors Matter in AI-Driven Systems Research* ([arXiv:2611.10329](https://arxiv.org/abs/2611.10329)),
  find that frontier models that identify a simulator's limitation still often make the wrong design
  choice. We ask the complementary question, what a wrong simulator costs a planner, and add a
  classical repair as the baseline.
- **Over-trust in tools.** Yang et al. (2026), *Agents' Overreliance on Unreliable Tools*
  ([arXiv:2609.05587](https://arxiv.org/abs/2609.05587)), show agents adopting corrupted tool outputs
  and rarely warning users. Our *naive* arm is the planning version of this, and its cost can exceed
  doing nothing.
- **Language models building simulators.** Holt et al. (2025), *G-Sim: Generative Simulations with
  Large Language Models and Gradient-Free Calibration*
  ([arXiv:2506.09272](https://arxiv.org/abs/2506.09272)), let a model propose a simulator's
  structure and calibrate its parameters on data. Our search plays the structural role without a
  model, which isolates what the model contributes.
- **Robustness of tool-using agents.** Zhou et al. (2026), *AgentRobustBench: A Sim-to-Real Benchmark
  and Domain-Randomized RL Recipe for Tool-Use Agents*
  ([arXiv:2605.11928](https://arxiv.org/abs/2605.11928)), find that perturbations of transitions hurt
  agents far more than perturbations of observations. That matches our finding that errors about the
  effects of actions cost most.
- **Learning interactions from outage data.** Zhou, Dobson, Wang et al. (2019), *A Markovian influence
  graph formed from utility line outage data to mitigate large cascades*
  ([arXiv:1902.00686](https://arxiv.org/abs/1902.00686)), build cascade models from observed outages
  of the same utility rather than from the network's topology. Our count of pairs without a common
  substation measures how much such data-driven links are needed.

## 6. Discussion

In every study the language model's possible edge shrank once a fair classical rival was in the
room. That rival was a search with good statistics and a modest budget. We do not conclude that
models are useless here. We conclude that the worlds we, and most benchmarks, can generate carry no
meaning. Their node names are labels, and their hidden causes are drawn at random. In such worlds,
knowing that two plants share a river, or two services share a library, cannot help, because nothing
in the world works that way.

We then built that test (4.6): systems and hidden causes written in words by agents that had not
seen the method. It answered a prior question first. Knowing those causes barely changed a decision,
and the planner on those systems isolates about once per mission, so causes tied to isolation rarely
fire. The [direction study](direction.md) then showed that what makes planning worse than doing nothing
is not whether an error concerns the world or the actions, but whether it flatters the plans the
planner picks. A fair test of a reader therefore needs hidden causes of that kind, and a measure of
what they do to decisions, not only to the prediction of failures.

## 7. Limits

- All decision worlds are simulated. Parameters are plausible, not measured, and only the outage
  records are real.
- The main study used a rule-based reasoner. Language models were measured as a ceiling (4.2), not
  run in 3,600 missions.
- The author of the search also wrote the hidden causes, and its language contains *rebound* exactly.
  Causes written by others would be harder.
- Incident timelines are complete and exact in simulation. Real ones are not.
- The attacks use declared links only. No penetration test was done.

## 8. Reproducing

```bash
pip install -e ".[dev]"
adie experiment experiments/uncertainty-study.yaml     # 4.1
python research/value_of_information.py planner        # 4.2, also: facts, reports, operator
python research/wrong_simulator.py judgement            # 4.3, also: search-judgement
python research/real_outages.py                         # 4.4, needs the public outage pages
python research/attacker_study.py judgement             # 4.5
python research/meaningful.py judgement                 # 4.6
python research/figures.py                              # the figure
```

Detailed plans and results: [research protocol](research-protocol.md),
[value study](value-study.md), [wrong simulator](wrong-simulator.md), [attacker](attacker.md),
[hidden causes with a meaning](meaningful-causes.md).
