# Probe, then commit

Not registered in advance. Code: [`research/cautious.py`](../research/cautious.py). Results:
[`results/cautious/`](../results/cautious/) (evaluation on commit 9a276c4, seeds 97000–97019).

## Question

The self-check of [`self-check.md`](self-check.md) sees the consequences of the planner's own
actions, but only after a decision period. By then, the isolations of the first decision have done
most of the damage. Can the planner act on the check before the damage, by making its first action
small?

## Method

- **The probe.** At most one isolation per decision until the planner has seen one decision period
  with an isolation.
- **The rule, with no parameter.** After a period with an isolation, compare the period's self-check
  with the gain the planner believed the period's plan would bring (forecast loss of doing nothing
  minus forecast loss of the plan).
  - For an error the plan triggers, the check estimates the planner's optimism, so the period's true
    gain is about the believed gain minus the check.
  - The rule stops isolating once the check exceeds the believed gain, that is, once the observed true
    gain of isolating is negative. Otherwise it lifts the limit to the usual three isolations.

## Arms

| Arm | What it does |
|---|---|
| search | greedy Monte Carlo, up to three isolations per decision |
| rule | the rule from a full first decision |
| start | one isolation first, then three, without the rule (caution alone) |
| probe | the start with the rule |
| quick | the probe with periods of 2 then 4 steps, so one more decision (exploratory) |
| capped | one isolation per decision throughout |
| never | no isolation |

Doing nothing is the reference.

## Design

- **Systems.** The eight systems of the exact account and the 24 written systems of
  [`direction.md`](direction.md), where a phantom remote did harm.
- **Worlds.** 20 new worlds per system. No error, and each cause missing and phantom, at full
  strength.
- **Unit.** Systems are the unit.
- **Planned comparisons.** Six comparisons were written in the script before the run, with Holm
  correction over them:
  - the probe against the search and against doing nothing, for a missing rebound;
  - the probe against the start and against doing nothing, for a phantom remote;
  - the probe against the search and against doing nothing, with no error.

## Results

Loss of each arm minus doing nothing (mean ± 95% half-width over 32 systems):

| Error | Search | Rule | Start | Probe | Quick | Never |
|---|---|---|---|---|---|---|
| none | −0.037 ± 0.014 | −0.036 | −0.036 | −0.034 ± 0.013 | −0.035 | −0.030 |
| missing storm | −0.007 ± 0.004 | −0.006 | −0.006 | −0.006 ± 0.004 | −0.004 | −0.005 |
| phantom storm | −0.006 ± 0.012 | −0.004 | −0.005 | −0.003 ± 0.011 | −0.001 | +0.002 |
| missing remote | −0.033 ± 0.008 | −0.033 | −0.031 | −0.030 ± 0.007 | −0.035 | −0.024 |
| phantom remote | +0.030 ± 0.020 | +0.027 | +0.034 | +0.031 ± 0.015 | +0.029 | +0.019 |
| missing rebound | +0.024 ± 0.020 | +0.012 | +0.019 | +0.007 ± 0.013 | −0.004 | −0.030 |
| phantom rebound | −0.029 ± 0.011 | −0.029 | −0.029 | −0.029 ± 0.011 | −0.032 | −0.029 |

- **The missing rebound, the error the check can see.**
  - The probe lowered the loss of the search by 0.017 ± 0.011 (p = 0.004, Holm 0.012). It was lower on
    20 of the 32 systems, higher on none, and equal on the other twelve.
  - That is an estimated 70% of the harm (bootstrap over systems: 45% or more).
  - Planning was then not detectably worse than doing nothing: +0.007 ± 0.013 (Holm 0.28).
  - On the eight systems, where the harm lives, the harm went from +0.092 to +0.035.
  - Both parts help: caution alone lowered the loss by 0.004, the rule alone by 0.012.
  - At the probe, the check read +0.009 against a believed gain of 0.008. In the other conditions it
    read between −0.002 and +0.003, against gains of 0.007 to 0.016.
- **The phantom remote, the error the check cannot see.**
  - The probe did nothing measurable against the search: +0.002 ± 0.006.
  - The rule stopped in 28% of those worlds, although the check averaged −0.002. It removed 8% of the
    harm left by caution (0.003 ± 0.002, Holm 0.006).
  - Planning stayed worse than doing nothing: +0.031 ± 0.015 (Holm 0.001).
  - Even never isolating stayed worse (+0.019 ± 0.011): the phantom distorts the rest of the plan too.
- **The price of caution, with no error.**
  - 0.003 ± 0.002 (p = 0.035, Holm 0.071), about 7% of the value of planning.
  - On the eight systems, 0.010 (13%). There the rule stopped without need in 42% of the worlds.
- **The quick probe, exploratory.**
  - For a missing rebound it went further: −0.004 ± 0.012 against doing nothing, 0.011 below the probe.
  - It had no detectable cost with no error.
  - But part of its stops are noise (45% of the phantom-remote worlds), and it decides once more than
    the other arms.

## Reading

Hindsight about one's own actions becomes foresight when the first action is small. About one's
fears, no observation of what one did helps.

## Limits

- **Benefits after the period are ignored.** The rule compares one period's check with one period's
  believed gain, which explains the false stops.
- **One error tested.** Its success concerns the error the check was designed for.
- **One isolation can still harm.** When the error is strong, a single isolation can still do harm.
- **Effects are small** in mission loss.
