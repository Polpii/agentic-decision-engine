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

## Results, judged once on seeds 84000 to 84039 (2026-12-23)

200 worlds per cell (40 seeds on five systems), 2,400 jobs, about 2 h 40 min. Every row is in
[results/generality/judgement.csv](../results/generality/judgement.csv). The file `check.csv` next
to it is the one-seed technical check on development seed 74900; it decides nothing. The report
is printed by `python research/generality.py report judgement`.

### Mark 1 is met

`naive` minus `waiting`, `rebound` level 3, 95% intervals, Holm p over the nine cells:

| Planner | 0.2 | 0.4 | 0.6 |
|---|---|---|---|
| greedy_mc | +0.096 ± 0.016 | +0.089 ± 0.014 | +0.094 ± 0.014 |
| cem | +0.090 ± 0.015 | +0.086 ± 0.014 | +0.082 ± 0.013 |
| milp | +0.107 ± 0.016 | +0.104 ± 0.015 | +0.103 ± 0.015 |

Holm p < 0.0001 in all nine cells. On each grid alone, the nine cells averaged per seed:
ieee39 +0.120 ± 0.018, ieee57 +0.102 ± 0.019. Both intervals lie above zero.

### Mark 2 is not met

`search` minus `informed`, `rebound` level 3. The upper end must be below 0.010:

| Planner | 0.2 | 0.4 | 0.6 |
|---|---|---|---|
| greedy_mc | +0.007 ± 0.006 | +0.019 ± 0.009 | +0.014 ± 0.007 |
| cem | +0.001 ± 0.008 (met) | +0.011 ± 0.008 | +0.014 ± 0.007 |
| milp | +0.012 ± 0.007 | +0.017 ± 0.009 | +0.012 ± 0.007 |

Met in one cell of nine. On average the search recovers about 90% of what `naive` loses to
`informed`, but not within the margin set in advance.

### Mark 3 is met

`naive` minus `informed` at level 3 is larger for `rebound` (0.092 to 0.141) than for `remote`
(0.030 to 0.059) and `storm` (0.005 to 0.011) in all nine cells.

### By system (not planned, descriptive)

Nine cells averaged per seed, 40 seeds each:

| System | `naive` − `waiting` | `search` − `informed` | search chose a group cause |
|---|---|---|---|
| cybersecurity | +0.214 ± 0.021 | +0.060 ± 0.022 | 165 of 360 |
| supply_chain | −0.002 ± 0.013 | +0.001 ± 0.003 | 6 of 360 |
| infrastructure | +0.039 ± 0.018 | −0.000 ± 0.003 | 36 of 360 |
| ieee39 | +0.120 ± 0.018 | +0.001 ± 0.002 | 0 of 360 |
| ieee57 | +0.102 ± 0.019 | −0.003 ± 0.003 | 0 of 360 |

The failure of mark 2 comes from one system. When the search chose a cause triggered by isolation,
its gap to `informed` averaged 0.0002 over 1,593 worlds; when it chose `storm`, 0.10 over 207. On
the supply chain, trusting the map costs nothing against waiting, so the first result is not
universal either: it needs plans that isolate.

### What the paper says

The claim that a wrong belief about one's own actions makes planning worse than doing nothing is
kept, across planners, noise and both grids, with the size depending on the system. The claim
that the search repairs it is narrowed to "most of it, not within the pre-set margin, and
unreliably on one system".
