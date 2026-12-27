# Can a planner see its own optimism without a twin?

*Not registered in advance.* Written 2026-12-26, after the fifth round of reviews of the paper, which
noted that the exact account of [`decomposition.md`](decomposition.md) needs a twin of the true world.
The check, the gate, the arms and the analyses were written before the evaluation seeds ran:

- code: [`research/self_check.py`](../research/self_check.py);
- development: seeds 93310 to 93315;
- evaluation: run once on seeds 96000 to 96019, on committed code (ae3173a).

An earlier attempt at the evaluation ran out of memory and wrote nothing; the rerun used four workers
instead of ten, which does not change any result.

## Idea

Write the simulator's error on a plan as R(a): true loss minus believed loss. Then the optimism of a
decision, believed gain minus true gain, is

    omega = R(executed plan) - R(doing nothing)

- **The first term can be seen.** During the period after a decision, the world executes the plan and
  nothing else. The loss the world shows, minus the loss the simulator forecast, estimates it.
- **The second term cannot.** It concerns a trajectory that is never executed once the planner acts.
  No statistic of the executed trajectory identifies it without an assumption.

The **self-check** makes that assumption local:

- **Touched components.** A component is touched by a plan when the plan changes its forecast loss by
  at least a tenth of the largest change.
- **Untouched components are the controls.** On them the plan and doing nothing coincide in the
  simulator. Their residual per unit of criticality stands in for the error under either.
- **The check.** It is the residual of the touched components minus what they would show at that rate,
  a difference in differences, summed over decisions.
- **What it sees.** Errors that spread evenly whatever the plan cancel. Errors the plan triggers near
  where it acts show up.
- **What it cannot see.** Errors about inaction located where the planner acts, such as a phantom cause
  the planner acts to prevent.
- **What it reads.** The realized outcomes of the period: which components failed and what each served.
  It does not read the noisy sensor readings.

The **gated** planner stops isolating for the rest of the mission once the summed check exceeds 0.01 of
mission loss. That threshold was fixed before the development seeds and not changed after them.

## Design

- **Worlds.** Those of the decomposition study: eight systems, no error, and each hidden cause missing
  and phantom at full strength.
- **Seeds.** 20 new worlds per system and condition.
- **Arms.** The search with the twin's account and the self-check; the gated search; never isolating;
  doing nothing.
- **Naive comparison.** The residual summed over all components, with no control group.

## Results

`python research/self_check.py report evaluation`. Means over the eight systems.

| Error | Optimism (twin) | Residual | Self-check | Gate fired | Search − nothing | Gated − search |
|---|---|---|---|---|---|---|
| none | −0.011 ± 0.010 | +0.055 | +0.002 ± 0.002 | 35% | −0.075 ± 0.056 | +0.004 ± 0.007 |
| missing storm | +0.055 ± 0.032 | +0.116 | +0.006 ± 0.006 | 41% | +0.003 ± 0.010 | −0.000 ± 0.002 |
| phantom storm | −0.028 ± 0.028 | −0.020 | +0.004 ± 0.003 | 33% | −0.044 ± 0.045 | +0.005 ± 0.007 |
| missing remote | +0.020 ± 0.020 | +0.134 | +0.005 ± 0.008 | 33% | −0.039 ± 0.024 | +0.001 ± 0.003 |
| phantom remote | +0.069 ± 0.048 | −0.016 | −0.001 ± 0.006 | 41% | −0.032 ± 0.048 | +0.002 ± 0.007 |
| missing rebound | +0.164 ± 0.081 | +0.102 | +0.027 ± 0.013 | 73% | +0.097 ± 0.055 | −0.028 ± 0.025 |
| phantom rebound | −0.002 ± 0.009 | +0.047 | +0.003 ± 0.003 | 26% | −0.045 ± 0.041 | 0 |

- **The forecasts are wrong almost everywhere.** The residual is positive in every condition with a
  missing cause, and even with none. Above 0.01, it would fire in 95% of the worlds without a phantom,
  harmful or not.
- **The analyses written before the run.** Pooled over all worlds, the self-check's Spearman
  correlation with the twin's optimism is 0.17, against 0.32 for the residual. Its AUC for a negative
  true gain is 0.59, against 0.62. On these measures it does not beat the plain residual.
- **Its value is specificity, after the run.** The self-check moves mainly for a missing rebound, the
  one condition where planning lost. It is small but above zero in three other conditions (0.002 to
  0.006).
  - It was designed after the exact account had shown that condition to be harmful, on the same
    systems; only the worlds are new.
  - It separates those worlds from the rest with an AUC of 0.78, the residual 0.72. The bootstrap
    interval over systems of the difference, [−0.004, 0.118], includes zero.
  - Within that condition its Spearman correlation with the twin's optimism is 0.43, the residual's
    0.62.
- **It is weak on single worlds.** It flags worlds where planning lost more than 0.02 with an AUC of
  0.60; the residual reaches 0.65. Part of the reason is that the harm of one sampled mission is noisy.
- **Blind to the phantom remote, as predicted.** Its optimism (+0.069) lies in what the planner fears
  from inaction. The check reads −0.001.
- **The gate helps, too late.**
  - It lowered the harm of a missing rebound by an estimated third (p = 0.031 uncorrected, Holm 0.56,
    so not established).
  - Its false alarms cost nothing measurable.
  - The gated planner still lost to doing nothing (+0.069) and to never isolating (by 0.112). The check
    fires after the first period at the earliest, when the first isolations have done their damage.

## Reading

A planner can audit the consequences of its actions, but not its fears, and a phantom danger it acts
against did harm on the written systems of [`direction.md`](direction.md). A check of forecasts against
outcomes is informative about harm only when it is restricted to where the plan acts. Even then, it
detects an action-triggered error after the first decision that triggers it.

A planner that acts on the check after a cautious first decision is studied in
[`cautious.md`](cautious.md).
