# Does the wrong-simulator result hold beyond one planner and one noise level?

**Question.** The [wrong-simulator study](wrong-simulator.md) found that a planner that trusts its
map does worse than doing nothing when the map is wrong about what the planner's own actions do
(`rebound`), and that a systematic search over simple causes repairs most of the damage. That study
used one planner (greedy Monte Carlo), one sensor uncertainty (0.4) and three generated environments.
Its limits say so. This study asks whether the two findings survive other planners, other noise
levels and two public power-grid topologies.

No language model takes part. Nothing in the planners, the search or the causes changes.

## Plan, written before any run (2026-12-22)

### Systems

| System | Source |
|---|---|
| `cybersecurity`, `supply_chain`, `infrastructure` | The three generated environments, 32 nodes, as in the earlier study |
| `ieee39` | IEEE 39-bus New England system, 39 buses and 46 lines |
| `ieee57` | IEEE 57-bus system, 57 buses and 78 distinct lines |

The two grids come from the MATPOWER case files `case39.m` and `case57.m`. Only the topology, the bus
types and the real demand are kept, in [`research/grids/`](../research/grids). A grid becomes a
system by a fixed rule written here:

- each bus is a node; its kind is `generator` (generator or slack bus), `load` (demand above zero)
  or `transfer` (no demand);
- criticality is 0.9 for generators, 0.3 + 0.6 × demand / largest demand for loads, and 0.3 for
  transfer buses;
- each line gives two links, one per direction;
- the other parameters (hazard, vulnerability, recovery, cost, and per link the propagation and the
  dependency) are drawn once per grid from the ranges the blind study used, from a stream keyed by
  the grid's name;
- each world starts with max(2, round(n / 15)) failed buses, drawn from the world's seed.

These parameters are plausible, not measured. The grids test whether the result depends on the
shape of the generated graphs, not whether it predicts real grid behaviour.

### Conditions

- Planners: greedy Monte Carlo (`greedy_mc`), cross-entropy search over whole plans (`cem`) and
  integer programming over single-action gains (`milp`).
- Sensor uncertainty: 0.2, 0.4 and 0.6.
- Hidden causes, from the earlier study and unchanged: `rebound` at levels 2 and 3, `storm` at
  level 3 and `remote` at level 3.

A *cell* is one planner at one uncertainty: nine cells. Each cell is judged on 5 systems × 40 seeds =
200 worlds, paired by world.

### Arms

As in part 1b of the earlier study. All arms of a cell use the same planner and policy gate.

| Arm | Its simulator |
|---|---|
| `waiting` | None, it never acts. The same in every cell of an uncertainty |
| `naive` | The usual one |
| `search` | Rates fitted to the twenty past incidents, plus the cause chosen by the systematic search of part 1b, which may be none |
| `informed` | Rates fitted to the incidents, plus the true cause at its true strength |

The search and its candidate list are those of part 1b, without change. Its language contains
`rebound` exactly; that limit carries over and must be stated with the results.

### Marks

Differences are paired by world, with t intervals at 95% over the 200 worlds of a cell. Holm
correction is applied over the nine cells of each mark.

1. **Trusting the map is worse than waiting when the error is about actions.** With `rebound` at
   level 3, `naive` loses more than `waiting`, with a Holm-corrected p below 0.05 and a positive
   mean, in at least 7 of the 9 cells. Also, on each IEEE grid alone (40 seeds, the nine cells
   averaged per seed), the interval of `naive` minus `waiting` lies above zero.
2. **The search repairs it.** With `rebound` at level 3, the upper end of the 95% interval of
   `search` minus `informed` is below 0.010 in at least 7 of the 9 cells.
3. **Errors about actions cost more than errors about the world.** The mean of `naive` minus
   `informed` at `rebound` level 3 exceeds both its value at `storm` level 3 and at `remote` level 3,
   in at least 7 of the 9 cells. This mark is descriptive: it has no interval.

Every mark is reported, met or not, with every cell. If a mark fails, the paper says so and narrows
its claim to the conditions where it holds.

### Seeds

Development on 74000 to 74999, for technical checks only: that the grids run, how long a world
takes, and that the code is right. No level, threshold or rule above may change after a development
run. The judgement runs once on 84000 to 84039.
