# Does the self-check carry information?

Not registered in advance. Code: [`research/blind_caution.py`](../research/blind_caution.py). Results:
[`results/blind-caution/`](../results/blind-caution/) (evaluation on commit 7b1c7eb, seeds 98000–98019;
the code that decides the worlds is unchanged since b13f10b).

## Question

The probe of [`cautious.md`](cautious.md) isolates one component, then stops once its self-check
exceeds the gain it believed in. It removed most of the harm of a missing rebound. Two questions
remained:

- Is it the self-check that helps, or only the stopping? A rule that stops as often, at random, might do
  as well.
- How does the probe compare with cautious methods from the literature?

Section 4 of the paper adds a third reason to ask. While the plan acts on a fear, what follows says
little about whether the fear is true. For a missing rebound, which the check can see, it may help.

## Method

**Blind controls.** A random stop does not depend on the world. Its expected loss in a world is a
mixture of deterministic arms:

    E[loss] = Σ_T P(T) · loss(stop at T) + (1 − Σ_T P(T)) · loss(start)

Here "stop at T" is the cautious start with isolation forbidden from step T on. The study runs these
arms and builds two random controls from them, with no sampling noise:

- **matched:** stops at the probe's rate and times in the other worlds of the same system and
  condition. It knows the condition, which no blind rule does, so it is the harder control.
- **pooled:** the same, pooled over conditions.

The stop shares are taken from the other worlds of the same system (leave one out). The one-seed check
showed that a control built from the same world equals the probe exactly. This was fixed before the
evaluation.

**Cautious methods from the literature.** Each is a change to the greedy search:

| Arm | What it does |
|---|---|
| penalty1–4 | an isolation must be believed to save λ more than it costs; λ = 0.002, 0.005, 0.01, 0.02 |
| confident1–2 | add an action only if its simulated gain exceeds z paired standard errors; z = 1.645, 3.09 |
| capped | at most one isolation per decision |

The prices were chosen on the check seed (98300), from the number of isolations alone. With no error,
isolations per mission went from 0.94 at no price to 0.81, 0.38, 0.16 and 0.03. The search's
objective already weighs the tail of the loss and draws the simulator's parameters from a prior.

**Other arms.**
- search, start, never;
- probe with margins of one half and two (check > gain/2, check > 2 gain);
- stop6, stop12, stop18, the deterministic arms of the random controls.

## Design

- **Systems.** The 32 systems of [`cautious.md`](cautious.md): the eight systems of the exact account
  and the 24 written systems.
- **Worlds.** 20 new worlds per system. No error, and each of storm, remote and rebound, missing and
  phantom, at full strength.
- **Unit.** Systems are the unit.
- **Planned comparisons.** Five, written in the script before the run, with Holm correction over them:
  1. missing rebound: probe − matched random control;
  2. phantom remote: probe − matched random control;
  3. no error: probe − matched random control;
  4. missing rebound: probe − search;
  5. missing rebound: probe − capped.
- **Run.** Once. It was stopped and resumed twice, and its last part ran on a second machine after
  that machine reproduced one finished world exactly. Each world is fixed by its system and seed, so
  resuming changes no result.

## Results

Full report: [`results/blind-caution/evaluation.txt`](../results/blind-caution/evaluation.txt).

**Planned comparisons** (32 systems, mean ± 95% half-width, Holm over the five):

| Condition | Comparison | Difference | Holm p | Systems lower / higher |
|---|---|---|---|---|
| missing rebound | probe − matched random | −0.0001 ± 0.0020 | 1.000 | 12 / 11 |
| phantom remote | probe − matched random | −0.0002 ± 0.0008 | 1.000 | 17 / 15 |
| no error | probe − matched random | +0.0010 ± 0.0015 | 0.493 | 10 / 9 |
| missing rebound | probe − search | −0.0165 ± 0.0108 | 0.016 | 18 / 0 |
| missing rebound | probe − capped | −0.0041 ± 0.0025 | 0.009 | 16 / 2 |

- **The probe replicated.** For a missing rebound it beat the search and the cap. On the eight systems
  it took the harm from +0.096 to +0.038 against doing nothing, about 60%, as in the first study.
- **Random stops at its own rate did as well, in every condition.** The margins of one half and two
  gave the same answer (within 0.001 of their own matched controls).
- **The rule stops more often where its error is present, but stopping there saves no more than
  stopping at random as often.** Leaving
  out stops in the last period, which change nothing, it stopped on the eight systems in 74% of
  missing-rebound worlds against 32% with no error. Yet a blind rule that stops at random after the
  first decision with probability 0.6, chosen after the run to cost what the probe costs with no error,
  saved 0.0047 ± 0.0026 more than the probe for a missing rebound (p = 0.001) and 0.0052 ± 0.0022 more
  for a phantom remote (p < 0.001) over the 32 systems, and tied it on the eight (−0.003 ± 0.006).
  Stopping early matters more than stopping where the check fires. Random stops at a rate pooled over
  conditions, which copy the probe's later stop times, saved 0.006 ± 0.003 less than the probe.
- **For a phantom remote,** the rule stopped in 30% of the worlds on the written systems against 4% with
  no error, because the phantom changes what the planner believes and does.
- **A price on isolating did at least as well** (after the run). At λ = 0.005:
  - with no error, +0.001 ± 0.002 against the search over the 32 systems, and +0.003 ± 0.009 on the
    eight;
  - for a missing rebound, it saved 0.031 ± 0.011, which is 0.014 ± 0.008 more than the probe
    (p = 0.001); on the eight systems, the two did not differ detectably (0.006 ± 0.021) and planning
    was still worse than doing nothing (+0.032 ± 0.032);
  - for a phantom remote, on the 24 written systems where it did harm, it saved 0.011 ± 0.002 and the
    probe 0.004 ± 0.002;
  - on the eight systems it cost 0.022 ± 0.018 with a phantom storm and 0.008 ± 0.011 with a missing
    remote, against 0.014 ± 0.007 and 0.021 ± 0.015 for the probe.

  At λ = 0.01, on the eight systems, planning was no longer worse than doing nothing for a missing
  rebound (−0.004 ± 0.026). This price cost 0.016 ± 0.013 with no error, 0.033 ± 0.025 with a phantom
  storm and 0.022 ± 0.015 with a missing remote. At λ = 0.002 the price only tied the probe for a
  missing rebound (+0.001 ± 0.009).

  Until 2026-12-30 this page and the paper gave −0.004 ± 0.026 for λ = 0.005. It is the result of
  λ = 0.01.
- **The stricter confidence test** (z = 3.09) did best against the phantom remote (0.024 ± 0.002 on
  the written systems), at a cost of 0.007 ± 0.004 with no error.

Loss of each arm minus the search (mean over 32 systems):

| Arm | No error | Missing rebound | Phantom remote | Isolations (no error) |
|---|---|---|---|---|
| probe | +0.004 | −0.017 | −0.000 | 0.94 |
| random stop, matched | +0.003 | −0.016 | −0.000 | – |
| random stop, pooled | +0.003 | −0.011 | +0.002 | – |
| random stop, equal cost (after the run) | +0.004 | −0.021 | −0.006 | – |
| start | +0.002 | −0.007 | +0.003 | 1.18 |
| capped | +0.004 | −0.012 | −0.004 | 0.73 |
| price 0.002 | −0.001 | −0.016 | −0.004 | 0.99 |
| price 0.005 | +0.001 | −0.031 | −0.010 | 0.54 |
| price 0.01 | +0.004 | −0.041 | −0.013 | 0.21 |
| price 0.02 | +0.006 | −0.052 | −0.012 | 0.03 |
| confidence 1.645 | −0.001 | −0.006 | −0.010 | 1.16 |
| confidence 3.09 | +0.007 | −0.010 | −0.019 | 0.87 |
| never | +0.008 | −0.053 | −0.011 | 0 |

The search made 1.38 isolations per mission with no error.

## Reading

The self-check stops more often when the plan triggers an error, but its stops are worth no more
than blind ones of equal cost. For the error the plan triggers, the check can see it, but one period in
one world is too noisy to do better than chance at a matched rate. A standing bias toward doing nothing,
a price on isolating, did at least as well as the probe against both harmful errors. Its cost where
planning is worth something depends on the price and on the error, and no price was best everywhere.

## Limits

- **Comparisons with the price and the pooled control were made after the run,** and the prices were
  chosen on one seed.
- **The matched control knows the condition.** It uses the probe's rate in that condition, measured in
  other worlds of the same system, so it is a harder control than any blind rule could be.
- **Effects are small** in mission loss, and most of the harm arises on the eight systems.
