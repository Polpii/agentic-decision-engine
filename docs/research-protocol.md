# Research protocol

## Question

Do hybrid agentic systems make more reliable decisions under uncertainty than classical or purely
model-based approaches?

"Reliable" is measured in four ways:

| Measure | Meaning |
|---|---|
| Mean loss (primary) | Average mission loss |
| CVaR90 | Mean loss of the worst 10% of missions |
| Harm rate | Share of missions that ended worse than with no intervention on the same world |
| Violations | Policy denials on raw proposals, before the gate corrects them |

## Arms

| Family | Strategies |
|---|---|
| Baseline | No intervention |
| Classical | Runbook rules, greedy Monte Carlo, integer programming, cross-entropy search |
| Agentic | Reasoner alone (one call, no tools), single agent, multi-agent team |
| Hybrid | The team, plus optimisers and a computed arbiter |
| Reference | Clairvoyant: greedy planning on the true state and parameters, not deployable |

All arms face the same worlds, limits, policy gate and simulated approver, which accepts every
request.

## What the offline reasoner can and cannot show

The default reasoner is a **surrogate**: fixed rules behind the chat model interface. It makes the
pipeline free and reproducible. It also limits the claims:

- It **can** show what the orchestration contributes around a simple reasoner with limited
  attention: tools, team structure, optimisers, arbitration.
- It **cannot** show how well a language model decides. In particular, "Reasoner alone" is one
  rule of thumb here, and its violations are properties of that rule.

To study language models, set `reasoner` in the design file, as `experiments/llm-pilot.yaml` does.

## Design and analysis

- Factorial: 3 environments, 3 uncertainty levels, 40 seeds, 10 strategies. That makes 3,600
  missions.
- Seeds below 5000 were used while building the engine. The study uses seeds from 5000, which had
  not been run before.
- Comparisons are paired by world. The same seed gives the same world at every uncertainty level,
  so results are first averaged per (environment, seed). That leaves 120 independent units.
- Intervals are 95% percentile bootstrap intervals over those units. Tests are two-sided Wilcoxon
  signed-rank tests of the hybrid against each other strategy, with Holm correction. A difference is
  called reliable only when the adjusted p-value is below 0.05 and the interval excludes zero.
- `runs.csv` holds every mission. `adie analyse results/uncertainty-study` recomputes the statistics
  from it, and a test checks that the published summary matches.

## Decisions taken during development

These were made on development seeds and are recorded because they shape the result.

- **Planner objective.** Early planners compared benefits over a 12-step horizon with full costs,
  while missions are scored over 24 steps. This made every simulation-based strategy overspend. The
  planners now use the remaining mission and the same scale as the mission loss.
- **Inspections.** The planner may request inspections of uncertain critical nodes. The arbiter sees
  them as a pure cost and usually drops them. Adding them back raised the loss by 0.0068 (standard
  error 0.0005, 144 worlds), about their price, so they bring no measurable benefit with this
  reasoner. Run `python research/ablate_inspections.py` to repeat this.

## Threats to validity

- **Shared model.** Planners know the form of the dynamics and only misjudge its parameters and some
  links. Real systems also differ in form, which would hurt simulation-based strategies most.
- **Synthetic worlds.** The environments are plausible but not calibrated to data.
- **Unequal computation.** Strategies use different numbers of rollouts. Rollouts and latency are
  reported next to the loss for that reason.
- **The hybrid contains the greedy optimiser.** Doing at least as well as greedy search is partly by
  construction. The informative comparison is how much the extra candidates and arbitration add.
- **Latency** was measured with several workers running in parallel, so absolute values are higher
  than on an idle machine.

## Changes since the study

- 2026-12-19: the task message now states what each action costs, and roles without a simulator are no
  longer told a rule about simulations. This matters to language models only. The code hash therefore
  differs from the one in the study manifest. Replaying 144 of the 3,600 missions (all four agentic
  strategies, all conditions, seeds ending in 3) gave identical losses.
- 2026-12-19: a follow-up measured what a better reasoner or more information could add. See
  [value-study.md](value-study.md).
- 2026-12-25: the provenance record that every research script writes next to its results
  (`provenance` in `research/direction.py`) has an `uncommitted_changes` flag. The flag ran
  `git status` on the paths `research` and `src` from inside `research/`, so git looked at
  `research/research` and `research/src`, which do not exist. The flag was therefore always false. It
  is false, for example, in `results/physical-grids/pilot.json`, although that pilot ran on uncommitted
  code. The paths are now given from the top of the repository (`:/research`, `:/src`). Result files
  written before this fix record the right commit, but their flag carries no information.
- 2026-12-26: the first power-flow study ([physical-grids.md](physical-grids.md)) is withdrawn after
  the fourth round of reviews, and superseded by [power-grids.md](power-grids.md), whose conclusion
  is the opposite. Three studies added after the third round, [decomposition.md](decomposition.md),
  [baselines.md](baselines.md) and [power-grids.md](power-grids.md), were not registered in advance.
  Their evaluations ran on commit be4a1ce with the fixed provenance check. The rerun of the
  decomposition evaluation on that commit gave the same file, byte for byte, as its first run on
  891de6e.
- 2026-12-26: two more studies, after the fifth round of reviews, were not registered in advance:
  [self-check.md](self-check.md), a check of the planner against its own forecasts that needs no twin,
  and [feedback-grids.md](feedback-grids.md), a third power-flow world whose line trips raise the
  hazard of the buses they connect.
  - Their code was committed (b0658b5, ae3173a) before either evaluation ran.
  - A first evaluation attempt ran out of memory, and a second was cut off when the computer shut down.
    Neither wrote any result. The evaluations were then run once each, with four workers.
  - The feedback study's provenance file records the commit at the end of its run (b9a0538). Commits made during
    the run touched only `docs/`, `paper/` and `results/`, so the code under `research/` and `src/` is
    that of ae3173a.
- 2026-12-27: one more study, after the sixth round of reviews, was not registered in advance:
  [cautious.md](cautious.md), a planner that probes with one isolation and stops once its self-check
  exceeds the gain it believed in.
  - The rule has no parameter, so no development seeds were used.
  - The quick probe, and the budget of its decisions, were added after a timing run on three worlds.
    The one-seed check then showed that its rule often stops on noise. The rule was not changed.
  - The code was committed (9a276c4) before the evaluation ran, and the evaluation ran once, with
    four workers.
- 2026-12-27: one more study, while preparing the TMLR version, was not registered in advance:
  [blind-caution.md](blind-caution.md). It asks whether the probe's self-check carries information or
  whether any caution does as well. It compares the probe with random stops at the probe's rate and
  with cautious methods from the literature, and replicates the probe on new worlds.
  - Its five planned comparisons are written in the script.
  - The four prices of the penalty arms were chosen on the check seed (98300), from the number of
    isolations alone, with no error and no other arm.
  - The one-seed check showed that the matched random control read the world it controlled. It was
    changed, before the evaluation, to take its rates from the other worlds of the same system.
  - The code was committed (b13f10b) before the evaluation ran. The evaluation ran once. It was
    stopped twice, once to write each finished world at once (7b1c7eb) and once when the computer was
    turned off, and resumed each time; each world is fixed by its system and seed, so resuming changes no
    result. The last part ran on a second machine (eef133e, which only lets two machines share a run),
    after it reproduced one finished world exactly. The code that decides the worlds is that of
    b13f10b.
  - The comparisons of the probe with the pooled random control and with the price were made after
    the run.
- 2026-12-30: a rerun of the worlds of the blind-caution study, [harm-parts.md](harm-parts.md), asked for
  by a review and not registered in advance. It was written after those results were known. It splits
  the loss into failures, service and spending, measures the coupling bound, and adds one condition where
  the feared links are real.
  - The code was committed (eca49e5) before the evaluation ran, once, on another machine. All 31,360
    losses it shares with the blind-caution study are equal.
- 2026-12-30: the paper and [blind-caution.md](blind-caution.md) gave the result of one price for another
  (−0.004 ± 0.026 belongs to λ = 0.01, not 0.005). Both are corrected.
