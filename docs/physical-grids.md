# A world with power flows (not registered in advance) — WITHDRAWN

> **Withdrawn on 2026-12-26 and superseded by [`power-grids.md`](power-grids.md).** The fourth round of
> reviews found this study flawed, and its main conclusion did not survive a corrected world:
>
> - the grids were in near-total collapse even without physics (doing nothing left 61 to 74% of
>   demand unserved);
> - overloads destroyed buses instead of tripping lines;
> - ratings were set by a rule although the cases carry rateA;
> - synchronous condensers were counted as generation, and the dispatch of IEEE 57 exceeded the
>   units' limits;
> - "positive audited optimism in 101 of 104 losing worlds" matched the base rate (positive in 97% of
>   all worlds);
> - in demand not served, the topological planner beat doing nothing in all 18 cells.
>
> The text below is kept unchanged as the record of what was run.


Date: 2026-12-24. Asked for by the third round of reviews: do the findings survive a true world in
which the overload that follows the loss or isolation of a bus is set by how power flows
redistribute, while the planner keeps its topological simulator?

**This study was not registered in advance.** Its settings were chosen on development seeds, it was
run once on new seeds on committed code (670ac4d), and every number it produced is reported here and
in the paper. Its analyses were not fixed before the run.

## Design

- Grids: the six of docs/isolation-repair.md (IEEE 14, 24, 30, 39, 57 and RTS-GMLC 73), built by the
  same rule. `research/grid_physics.py` adds, for the same buses and lines, line reactances (parallel
  circuits combined), generator output and capacity, and demand from the MATPOWER case files
  (`research/grids/physics/`).
- Physics (`research/physics.py`): a failed or isolated bus leaves the network with its lines, demand
  and generation. In each island, generation is scaled to the demand, or demand is shed in proportion
  where the island cannot produce enough. A DC power flow gives line flows. Ratings are
  (1 + margin) × the intact flow, with a floor of 0.25 × the mean intact flow. A line above its
  rating adds `k × overload` to the hazard of its two end buses; hardening reduces it like any hazard.
- Worlds: the usual topological dynamics plus these overloads, at `k` = 0 (control), 0.1 and 0.4,
  margin 1.0; uncertainty 0.4; 30 worlds per grid, seeds 94000–94029.
- Arms (greedy Monte Carlo, topological simulator): waiting; naive, audited at every decision against
  the same simulator with the power flow; never (isolation forbidden); phantom (a phantom `rebound` at
  full strength); search over twenty incidents with random operators, and with reactive operators.
  The search may choose any family; none is the truth. A planner whose simulator runs the power flow
  was too slow to include.
- Also recorded: the share of demand not served, averaged over the mission.

## How the settings were chosen

1. Pilot, seed 92000, one world per grid, `k` = 0.5 and 2.0 with margin 0.5
   (`results/physical-grids/pilot.csv`, run on uncommitted code): doing nothing left 79–84% of demand
   unserved; the grids collapsed. Dropped.
2. Loss of doing nothing only, seeds 92100–92102 (18 worlds), `k` in {0, 0.05, 0.1, 0.2, 0.4} and
   margin in {0.5, 1.0} (a scratch script, not kept): doing nothing lost 0.63 with no physics and
   0.68–0.77 with it. We kept margin 1.0 and `k` = 0.1 and 0.4, a moderate and a strong setting,
   and added `k` = 0 as a control. No planner was run in this step.

## Results (`results/physical-grids/evaluation.csv`)

Grids as the unit, means ± 95% half-widths over the six grids.

| k | Demand not served, nothing → naive | Naive − nothing | Naive − never | Phantom − naive | Search − naive | Search − never |
|---|---|---|---|---|---|---|
| 0 | 61% → 32% | −0.127 ± 0.084 | −0.065 ± 0.024 | +0.058 ± 0.023 | +0.002 ± 0.014 | −0.063 ± 0.018 |
| 0.1 | 69% → 49% | −0.066 ± 0.071 | −0.033 ± 0.029 | +0.032 ± 0.026 | +0.016 ± 0.009 | −0.017 ± 0.028 |
| 0.4 | 74% → 60% | −0.026 ± 0.060 | −0.013 ± 0.020 | +0.016 ± 0.022 | +0.004 ± 0.014 | −0.009 ± 0.016 |

- Planning still beat doing nothing on average, but lost most of its value as the overloads grew. At
  `k` = 0.4 it did worse than doing nothing on IEEE 39 (+0.011), IEEE 57 (+0.018) and RTS 73 (+0.012),
  and in 93 of 180 worlds.
- With physics, in 101 of the 104 worlds where naive lost more than 0.02 to doing nothing, its audited
  optimism was positive. Across worlds, harm and optimism are uncorrelated (Spearman 0.00 at 0.1,
  −0.01 at 0.4); harm and the negative true gain correlate at 0.57 and 0.40.
- The phantom planner never isolated and still beat doing nothing on average (−0.069, −0.034,
  −0.010), though not on four grids at `k` = 0.4. Its audited optimism was positive with physics
  (+0.019, +0.036).
- The search mostly chose `isolated -> everyone` (89 and 81 of 180 worlds with random operators; 125
  and 108 with reactive ones), cut isolations from about six to 3.3 and 2.0 per mission, and did worse
  than naive (+0.016 ± 0.009 at 0.1, on all six grids). Without physics it chose a cause in 157 of 180
  worlds, all false, costing 0.002 ± 0.014.

Run `python research/physical_grids.py report evaluation` to print the full report.
