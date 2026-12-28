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
- **The rule, with no tuned threshold.** After a period with an isolation, compare the period's self-check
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
  - On the eight systems, where the harm arose, the harm went from +0.092 ± 0.063 to +0.035 ± 0.050,
    about 60% of it. Pooled over the 32 systems, planning was then not detectably worse than doing
    nothing (+0.007 ± 0.013, Holm 0.28), a figure the 24 harmless systems dilute.
  - Any rule that isolates less helps here: never isolating did better still, by 0.037.
  - What the check adds shows against caution without it. The probe beat the start by 0.012 ± 0.008
    and the cap of one isolation per decision by 0.006 ± 0.004 (p = 0.004, lower on 19 systems, higher
    on none).
  - At the probe, the check read +0.009 against a believed gain of 0.008. In the other conditions it
    read between −0.002 and +0.003, against gains of 0.007 to 0.016.
  - On the eight systems the rule stopped in 71% of these worlds and in 34–42% of the others: a
    specific but noisy signal.
- **The phantom remote, the error the check cannot see.**
  - The planned comparison, probe against start, was −0.003 ± 0.002 (Holm 0.006). The rule did help,
    contrary to the prediction that it could not, but little.
  - On the 24 written systems, where the phantom did harm (+0.057), the probe lowered the loss of the
    search by 0.006 ± 0.002, on 22 of them: a tenth of the harm.
  - The check averaged −0.002 at the probe. The rule stopped in 26% of those worlds on noise, against
    the small one-period gains of isolating, and fewer isolations are what helps against this error.
  - Planning stayed worse than doing nothing: +0.031 ± 0.015 pooled (Holm 0.001).
  - Even never isolating stayed worse (+0.019 ± 0.011): the phantom distorts the rest of the plan too.
- **The price of caution, where nothing harmful is hidden.**
  - Pooled: 0.003 ± 0.002 with no error (Holm 0.071), small because the written systems rarely isolate.
  - On the eight systems: 0.010 with no error (13% of the value of planning), and 0.012–0.013 for a
    missing remote and a phantom storm (24–34%). The rule stopped without need in about 40% of those
    worlds.
- **The quick probe, exploratory.**
  - For a missing rebound it went further: −0.004 ± 0.012 against doing nothing, 0.011 ± 0.006 below
    the probe. The length of the probe period matters.
  - It had no detectable cost with no error.
  - But part of its stops are noise (45% of the phantom-remote worlds), and it decides once more than
    the other arms.

## Reading

Hindsight about one's own actions becomes foresight when the first action is small. About one's
fears, observing what one did helps only by chance.

## Limits

- **Benefits after the period are ignored.** The rule compares one period's check with one period's
  believed gain, which explains the false stops.
- **No random-stop control here.** [blind-caution.md](blind-caution.md) added one on new worlds:
  random stops at the probe's rate in each condition did as well as the probe, and a fixed price on
  isolating did better.
- **Fixed choices not varied.** Zero margin, one-period horizon, probe of one isolation, the touched
  cut-off.
- **One error tested.** Its success concerns the error the check was designed for, on the systems it
  was designed on.
- **One isolation can still harm.** When the error is strong, a single isolation can still do harm.
- **Effects are small** in mission loss.
