# Does the repair do more than stop the planner from isolating?

## Plan, written before the judgement (2026-12-23)

### Why this study

Three reviews of the second version of the paper made the same point about the repair. Under a
missing overload on every neighbour of an isolated node (`rebound` 3), a planner that is simply
forbidden to isolate does as well as the planner that knows the cause (docs/direction.md:
+0.0003 ± 0.0008). In docs/search-robustness.md, the search "recovered 80%" of the loss for a cause
outside its language, mostly by choosing `isolated -> everyone`, which also amounts to "do not
isolate". So the earlier results cannot tell a repair that learns the mechanism from one that learns
to abstain. They also used incidents in which operators isolate at random, and the realistic
confounder, isolating a node because a failure is coming, was never tested.

The direction study also showed that isolating is worth more than 0.01 of mission loss on only three
of its 29 systems (the two IEEE grids, +0.08, and the enterprise network, +0.04). Errors about
isolation can only be tested where isolating matters.

### Design

- **Systems.** Six public grid topologies from MATPOWER: IEEE 14, 24 (reliability test system), 30,
  39 and 57 buses, and the 73-bus RTS-GMLC, turned into systems by the rule of docs/generality.md.
  The four new ones are imported with `research/grid_import.py`, which reproduces `ieee39.json`
  exactly. The IEEE 118-bus grid was planned first and dropped before any result: the software
  limits written systems to 80 components. Greedy Monte Carlo
  at sensor uncertainty 0.4, no fitted rates.
- **Hidden causes**, all with the per-link hazard of `rebound` 3 (0.4 per step):
  - *overload on every neighbour*: `rebound` 3, as before. Here abstaining is close to right.
  - *overload on generators only*: only generator buses next to an isolated bus are overloaded.
    Isolating a bus with no generator next to it stays safe. The language says this exactly
    (`isolated -> any neighbour -> a generator`).
  - *overload after a generator is isolated*: every neighbour is overloaded, but only while a
    generator bus is isolated. Isolating other buses stays safe. The language cannot say which
    isolated node triggers the overload, so this cause is outside it.
  - *no hidden cause*.
- **Incidents.** Twenty past incidents per world. Operators act at every decision point: *random*
  (isolate two failed nodes and restore two others at random, as before) or *reactive* (isolate the
  two working nodes with the most failed neighbours, as one would before an expected failure, and
  restore two failed nodes at random).
- **Variants.**
  1. overload on every neighbour, random operators;
  2. overload on generators only, random operators;
  3. overload after a generator is isolated, random operators;
  4. overload on generators only, reactive operators;
  5. overload on every neighbour, reactive operators;
  6. no hidden cause, reactive operators.
- **Arms per world.** `waiting` (never acts), `naive` (no cause), `reference` (the true cause),
  `never` (no cause, and isolation forbidden), `search` (the cause found from the incidents).
  Isolations per mission are counted for `naive`, `reference` and `search`.
- **The search** is the one of the paper (`research/incidents.py`, `search`), with the families
  `storm` and `remote` but never `rebound`, as before.

### Marks

Systems are the unit (six systems), one-sided t tests over systems, Holm correction over the three
marked variants (2, 3 and 4).

- **A variant is testable** if isolating is worth something there: `never − reference` has a mean
  above zero with one-sided p < 0.05. A mark on a variant that is not testable is reported as not
  met, with the reason.
- **Mark, for each of variants 2, 3 and 4: the search beats never isolating**, `search − never` has
  a mean below zero with Holm-corrected p < 0.05.

Everything else is reported as measured, with no mark: `naive − reference`, `never − reference`,
`search − reference`, isolations per mission, the causes the search chose, and false discoveries
with reactive operators and no hidden cause (variant 6).

### Seeds and provenance

- Timing and technical checks on 79950 (one world per system) and 79900 (part `check`);
  development on 79000 to 79002 if needed.
- Judgement once on 89000 to 89029 (30 worlds per system, 180 worlds).
- The result file has a JSON record of its seeds, the commit and whether the code had changes not
  committed. This plan and the code are pushed to the public repository before the judgement.

### What was seen before this plan was committed

The choice of systems used the isolation values of the direction judgement (seeds 86000 to 86019),
which is why the study uses grids. One timing run on 79950 (one world per system) checked that the code
runs and how long it takes. Its numbers were seen. The marks above were written before it; after it,
only the number of judged worlds changed, from 20 to 30 per system, because a world takes about two
minutes. Two runs before it failed on code errors (the reactive policy, and the 118-bus limit).
