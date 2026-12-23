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

## Results (judgement run once, 2026-12-23, commit 215da1d)

Six systems, 30 worlds each (180 worlds); systems are the unit. Files:
[results/isolation-repair/judgement.csv](../results/isolation-repair/judgement.csv) and its JSON
record. Losses against `reference` (mean ± 95% half-width over systems); isolations per mission of
`reference` / `search`.

| Variant | naive − ref | never − ref | search − ref | search − never | Isolations | Mark |
| --- | --- | --- | --- | --- | --- | --- |
| overload on every neighbour | +0.1721 ± 0.0710 | −0.0007 ± 0.0103 | +0.0000 ± 0.0001 | +0.0007 ± 0.0103 | 0.01 / 0.01 | – |
| overload on generators only | +0.0589 ± 0.0382 | +0.0261 ± 0.0176 | +0.0085 ± 0.0178 | −0.0176 ± 0.0136 | 3.07 / 3.44 | **met** (Holm p = 0.021) |
| overload after a generator is isolated | +0.0585 ± 0.0380 | +0.0415 ± 0.0234 | +0.0390 ± 0.0298 | −0.0024 ± 0.0294 | 5.21 / 4.36 | not met (p = 0.42) |
| overload on generators, reactive operators | +0.0589 ± 0.0382 | +0.0261 ± 0.0176 | +0.0045 ± 0.0118 | −0.0216 ± 0.0141 | 3.07 / 3.36 | **met** (Holm p = 0.016) |
| overload on every neighbour, reactive operators | +0.1721 ± 0.0710 | −0.0007 ± 0.0103 | +0.0000 ± 0.0000 | +0.0007 ± 0.0103 | 0.01 / 0.01 | – |
| no hidden cause, reactive operators | 0 | +0.0523 ± 0.0263 | +0.0018 ± 0.0083 | −0.0504 ± 0.0185 | 5.76 / 6.50 | – |

**Two of three marks met.** All three marked variants were testable (never isolating loses to the
reference). Shares, Σ over systems: with the overload on generators only, the search recovers 0.86 of
what trusting the map loses and keeps 0.67 of the value of isolating (0.92 and 0.83 with reactive
operators). With the trigger outside the language it recovers 0.33 and keeps 0.06. With reactive
operators and no hidden cause, the search chooses a cause in 91% of worlds (mostly
`failed -> what feeds it -> any node` 79 and `failed -> any neighbour -> any node` 45 of 180), at a cost
of +0.0018 ± 0.0083.

The timing run on 79950 was repeated on the committed code and is kept in
[results/isolation-repair/timing.csv](../results/isolation-repair/timing.csv).
