# A world with power flows, second version

*Not registered in advance.* Written 2026-12-26, after the fourth round of reviews of the paper. It
replaces the withdrawn study of [`physical-grids.md`](physical-grids.md). The world, the arms and the
analyses were written before the evaluation seeds ran:

- the world in [`research/power.py`](../research/power.py);
- the arms and analyses in [`research/power_grids.py`](../research/power_grids.py);
- the grid data from [`research/grid_power.py`](../research/grid_power.py).

The settings were chosen on seed 92500 and development seeds 92510 to 92512. The evaluation ran once,
on seeds 95200 to 95229, on committed code (be4a1ce, no uncommitted changes).

## What changed from the first version

| Reviewers' finding | Now |
|---|---|
| Overloads destroyed buses. | Overloaded lines trip, all at once. The flow is solved again until no line is overloaded, at most 30 rounds. Tripped lines close again at the next step. |
| Ratings were set by a rule. | Ratings are rateA from the case: IEEE 24, 30 and 39, and RTS-GMLC; none had to be raised. IEEE 14 and 57 have no rateA, so each line is rated at the largest flow it carries in the intact grid or after any single line outage (N-1 secure). |
| The IEEE 57 dispatch exceeded the units' limits. | In each island a deficit is shared by headroom up to each unit's maximum output, and a surplus is cut in proportion to output. Demand the island cannot produce is shed in proportion. |
| Synchronous condensers were counted as generation. | Units with no output in the case are excluded: the condensers, but also units that are off. Transformer taps are used. |
| The grids were in collapse. | Two initial failures, spread × 0.25, and no topological coupling of service along lines, since the physics supplies the coupling. Doing nothing now leaves 14 to 32% of demand unserved. |
| There was no physics-aware planner. | `informed` (called physics-aware in the paper) is the same planner, with the power flow in its simulator. |

Each bus serves its island's share of its demand: 0 if the bus is out of the network. The new hook
`Mechanism.served` multiplies the service of every bus by that share, in the world and in the
simulator of a planner that knows the physics.

## Diagnostics of the world

| Grid | Mean demand lost after one bus is out | Buses whose loss trips lines | Line overloads after one line outage |
|---|---|---|---|
| IEEE 14 | 28% | 5 of 14 | 0 |
| IEEE 24 | 6% | 3 of 24 | 1 |
| IEEE 30 | 4% | 3 of 30 | 1 |
| IEEE 39 | 17% | 19 of 39 | 18 |
| IEEE 57 | 7% | 13 of 57 | 0 |
| RTS-GMLC | 2% | 22 of 73 | 20 |

## Conditions and arms

- **Conditions.** All four share the same worlds:
  - topological: the earlier dynamics, as a control;
  - islands: islanding and shedding, no trips;
  - cascade: islanding, shedding and trips;
  - stressed cascade: as cascade, with demand and output × 1.1.
- **Arms.**
  - doing nothing;
  - `naive`: greedy Monte Carlo with the topological map, with the exact account of
    [`decomposition.md`](decomposition.md), whose twin knows the physics;
  - `never`: the same planner, with isolation forbidden;
  - `informed`: the same planner, with the physics.
- **Outcomes.** The mission loss, and the share of demand not served over the mission.
- **Inference.** Grids are the unit. Holm correction is applied over the 20 comparisons of each
  outcome.

## Results

`python research/power_grids.py report evaluation`. 30 worlds per grid, 180 per condition.

| Condition | Naive − nothing (loss) | Naive − nothing (unserved, points) | Informed − naive (unserved, points) | Nothing unserved | Optimism | Of it, physics |
|---|---|---|---|---|---|---|
| topological | −0.017 ± 0.033 | −5.3 ± 6.5 | 0 | 13.6% | −0.006 ± 0.010 | 0 |
| islands | −0.028 ± 0.056 | −7.7 ± 11.1 | −1.3 ± 1.0 (p 0.022) | 18.1% | −0.017 ± 0.028 | −0.009 |
| cascade | −0.034 ± 0.056 | −8.7 ± 11.2 | −4.2 ± 3.7 (p 0.033) | 27.7% | −0.024 ± 0.032 | −0.016 |
| stressed cascade | −0.033 ± 0.061 | −8.8 ± 12.5 | −5.0 ± 3.4 (p 0.012) | 31.7% | −0.026 ± 0.037 | −0.017 |

- **Correction.** No comparison survives Holm correction. The smallest corrected p is 0.25.
- **By grid.**
  - On IEEE 14, the topological planner gains a lot over doing nothing: 0.08 to 0.15 of mission loss,
    and 17 to 32 points of demand.
  - On RTS-GMLC it loses slightly to doing nothing in every condition, +0.002 to +0.003. This loss is
    already there in the topological control.
- **The account.** With the physics, the topological planner is pessimistic. Its simulator undervalues
  the plans it picks, because protecting a bus also protects the demand its loss would island. By the
  identity, pessimistic errors cannot make planning worse than doing nothing while the believed gain is
  positive.
- **Losing worlds.** Single worlds lost more than 0.02 to doing nothing in 28 to 36 of 180 per
  condition. The twin found a negative true gain in only 7 to 11 of them, so most such losses are the
  noise of one sampled mission.
- **Never isolating.**
  - It cost nothing.
  - Under stress it was slightly better than `naive` in mission loss: 0.005 ± 0.005, p = 0.035
    uncorrected.
  - The reason: an isolated bus loses its lines, which the physics punishes and the topological
    simulator does not.

## Limits found by the fifth round of reviews

- **No feedback from the physics to failures.** The physics changes what buses serve, not which buses
  fail: tripped lines close again at the next step and the spread stays topological.
  - The topological planner does not observe the physics. It therefore takes the same actions in all
    four conditions; its believed gain and its isolations are identical in all 180 worlds.
  - The conditions score the same trajectories differently.
  - The study cannot test whether errors about flows lead a planner into actions it would not
    otherwise take.
- **The reversal of the first study is confounded.** The regime and the physics changed together. It
  is not known which change removed the harm.
- **Ratings on IEEE 14 and 57 are derived, with no margin and no generator outages.** The rule is
  fragile: losing bus 2 of IEEE 14 blacks out the grid, and losing bus 6 or 7 of IEEE 57 trips about
  50 of its 78 lines. These two grids carry much of the result.
- **No operator response.** Trips are instantaneous at rateA, a long-term MVA rating compared with MW
  flows. There is no redispatch or shedding to relieve a line first.
- **The IEEE 57 dispatch is not the case's.** Its outputs fall 322 MW short of demand, so even the
  intact grid takes up the deficit by headroom.
- **Units with zero output are excluded.** The rule `Pg > 0` drops the synchronous condensers, but
  also units that are off. On RTS-GMLC, capacity is 9,076 MW against 8,550 MW of demand. Under stress
  the intact RTS-GMLC sheds 3.5% with no failure, so the stressed condition partly measures
  generation adequacy.
- **Isolation de-energises a bus.** That is not controlled islanding.

The natural next study would make trips persist and let overloads raise bus hazard, so that the
physics changes what the planner observes and does. That study is
[`feedback-grids.md`](feedback-grids.md).

## Reading

- **No harm out of collapse.** Out of collapse, a topological planner's choices kept their value when
  service follows a power flow, and its measured optimism about the physics was negative. With six
  grids, none of these estimates is significant.
- **The physics-aware planner.** A planner that knows the physics served up to a fifth more of the
  demand left unserved. With six grids, that gain is an estimate, not a finding.
- **What this does not show.** Because the physics does not feed back into failures, it does not show
  that errors about flows are harmless. It also does not explain why the withdrawn study found harm.
