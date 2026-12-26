# A world with power flows that cause failures

*Not registered in advance.* Written 2026-12-26, after the fifth round of reviews of the paper. It
follows [`power-grids.md`](power-grids.md), where the physics changed what buses serve but never which
fail, so the topological planner took the same actions in every condition. The world, the arms and the
analyses were written before the evaluation seeds ran:

- the world in [`research/power.py`](../research/power.py), parameter `feedback`;
- the arms and analyses in [`research/feedback_grids.py`](../research/feedback_grids.py);
- the self-check and the gate in [`research/self_check.py`](../research/self_check.py), described in
  [`self-check.md`](self-check.md).

The feedback strengths were chosen on seed 93500 and development seeds 93510 to 93512, looking at doing
nothing only. The evaluation ran once, on seeds 96200 to 96229, on committed code (b9a0538, no
uncommitted changes).

## What is new

- **Feedback.** During a step, each line the cascade trips adds a hazard κ to each bus at its ends that
  is still in the network, as damage from the fault and misoperation of protection. Failed buses stay
  failed until they recover, so trips last through the buses they damage. The physics now changes what
  fails, what the planner observes and what it does.
- **Choice of κ.** On the development worlds, mean mission loss of doing nothing was 0.177 at κ = 0,
  0.213 at 0.05 and 0.259 at 0.2. At 0.2 no grid exceeded 52% of demand unserved (IEEE 57), so we kept
  0.05 and 0.2.
- **The gate.** A planner that stops isolating once its self-check exceeds 0.01, the threshold fixed
  for the synthetic study.

## Conditions and arms

- **Conditions.** All four share the same worlds:
  - topological: the earlier dynamics, as a control;
  - cascade: the power flow with trips, no feedback (the second study);
  - feedback: κ = 0.05;
  - strong feedback: κ = 0.2.
- **Arms.** Doing nothing; `naive`, greedy Monte Carlo with the topological map, with the exact account
  (whose twin knows the physics) and the self-check; `gated`; `never`, isolation forbidden; `informed`,
  the same planner with the true power flow and feedback in its simulator.
- **Outcomes.** Mission loss, and the share of demand not served over the mission.
- **Inference.** Grids are the unit, 30 worlds each. Holm correction over the 20 comparisons of each
  outcome. The loss comparisons are repeated without IEEE 14 and 57, whose ratings are derived.

## Results

`python research/feedback_grids.py report evaluation`. 30 worlds per grid, 180 per condition.

| Condition | Nothing: loss / unserved | Naive − nothing (loss) | Informed − naive (loss) | Informed − naive (unserved, points) | Optimism | Of it, physics | Self-check |
|---|---|---|---|---|---|---|---|
| topological | 0.125 / 13.9% | −0.010 ± 0.026 | 0 | 0 | −0.008 ± 0.010 | 0 | +0.001 |
| cascade | 0.200 / 27.8% | −0.025 ± 0.045 | −0.011 ± 0.018 | −4.5 ± 4.1 (p 0.038) | −0.024 ± 0.032 | −0.014 | −0.002 |
| feedback | 0.256 / 34.9% | −0.027 ± 0.061 | −0.028 ± 0.027 (p 0.043) | −7.5 ± 5.3 (p 0.015) | −0.023 ± 0.040 | −0.011 | −0.003 |
| strong feedback | 0.292 / 38.8% | −0.018 ± 0.046 | −0.033 ± 0.027 (p 0.026) | −7.6 ± 5.4 (p 0.015) | −0.017 ± 0.033 | −0.006 | −0.002 |

- **The physics changes the actions.** Isolations differ from those of the cascade without feedback in
  16% (κ = 0.05) and 23% (κ = 0.2) of worlds. The planner isolates 0.6 to 0.7 buses per mission.
- **No harm detected, little exposure.** Naive minus nothing is negative in every condition, but its
  intervals reach +0.034 and +0.028 with feedback, and the negative means come from IEEE 14. Without
  IEEE 14 (computed after the run), −0.004 ± 0.009 and −0.000 ± 0.008 with feedback. On single grids
  the worst is +0.007. The planner isolates in 44 to 46% of worlds, almost never on RTS-GMLC.
- **Recurring feedback.** Tripped lines close again at the next step and the cascade is recomputed from
  the buses then out, so a line kept overloaded adds κ at every step.
- **Estimated pessimism.** The twin's estimate of the naive planner's optimism is negative in every
  condition, and so is the part due to the physics alone, but every interval includes zero. Without
  IEEE 14 the physics part is −0.002 ± 0.010 and +0.001 ± 0.014.
- **Value forgone.** The informed planner serves more demand than the naive one on every grid in every
  physical condition (18 of 18). With feedback the naive planner secures about half the demand the
  informed one secures (8.2 of 15.7 points at κ = 0.05, 7.0 of 14.6 at κ = 0.2).
- **Correction.** No comparison survives Holm correction; the smallest corrected p is 0.29 (informed −
  naive, unserved, both feedback conditions).
- **Without IEEE 14 and 57.** Informed − naive in loss is −0.014 ± 0.008 (p 0.011) at κ = 0.05 and
  −0.019 ± 0.026 at κ = 0.2. In demand (computed after the run), −4.8 ± 2.4 points (p 0.008) and
  −4.6 ± 2.0 points (p 0.005).
- **Never isolating.** It was slightly *better* than naive in every physical condition, by 0.006 to
  0.009 of mission loss (p 0.10 to 0.22). Isolating a bus removes its lines, which the physics punishes
  and the topological simulator does not see.
- **The self-check and the gate.** The self-check stayed between −0.003 and +0.001. The gate closed in
  8 to 11% of worlds and changed the loss by at most 0.001. As a predictor of the single worlds where
  naive lost to doing nothing, the self-check was no better than chance (area under the ROC curve 0.36
  to 0.47).

## Reading

- **Knowing the flows is worth demand; ignoring them did no detectable harm.** The robust result is
  that the physics-aware planner serves more demand on every grid. The naive planner was not
  detectably worse than doing nothing, but it isolated rarely, so the route to harm that the physics
  opens (isolating removes lines and pushes flow onto others; never isolating was slightly better than
  naive) was little exercised.
- **The net optimism is estimated negative, not established.** Its sign rests mainly on IEEE 14.
- **The self-check stayed quiet.** The action-triggered error here was small, and the losses of single
  worlds are mostly the noise of one sampled mission.
- **What this does not show.** That errors about flows cannot be harmful with more isolation, on other
  grids, at tighter operating points, with AC physics or with controlled islanding. The feedback is a
  modelling choice with one parameter.

## Limits

- Six grids, no correction survives; the direction is the same on every grid.
- The ratings of IEEE 14 and 57 are derived; the conclusions hold without them.
- DC, quasi-static flows; instantaneous trips at rateA; no redispatch; isolation de-energises a bus.
- The other limits of [`power-grids.md`](power-grids.md) apply.
