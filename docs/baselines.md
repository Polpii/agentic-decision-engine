# Simple remedies against the search

*Not registered in advance.* Written 2026-12-26, after the fourth round of reviews of the paper. The
design and its analyses were written in [`research/baselines.py`](../research/baselines.py) before the
evaluation seeds ran. The tuning check used seed 92400 and development seeds 92410 to 92412. The
evaluation ran once, on seeds 95100 to 95129, on committed code (be4a1ce, no uncommitted changes).

## Why

The reviewers asked for the remedies that the related work names, so that the search is compared with
something other than trusting the map and never isolating.

## Design

- **Variants.** The six variants of [`isolation-repair.md`](isolation-repair.md), on the same six grids
  (IEEE 14, 24, 30, 39, 57 and RTS-GMLC 73), with 30 new worlds per grid.
- **Plausible causes.** For each world: no cause, plus the three sentences of the search's language
  with the highest held-out log-likelihood gain over no cause. The function `incidents.scores` returns
  these gains; `search()` now uses it too and behaves exactly as before.
- **Arms.**
  - `averaged`: one simulator whose hazards mix the plausible causes, weighted by exp(held-out gain);
    no cause gets weight exp(0).
  - `union`: every plausible cause with a positive gain, added together.
  - `gate`: plans with the search's choice, then removes actions one at a time while that lowers the
    worst mean loss over no cause and the plausible causes with a positive gain.
  - `rule`: plans with the map, then drops isolations of buses next to a generator.
  - Also run: trusting the map, never isolating, the search and the reference.
- **Inference.** Systems are the unit, two-sided t tests, no correction. Every comparison was
  reported.

## Results

`python research/baselines.py report evaluation`. Loss against the reference planner, means over the
six systems.

| Variant | Trust map | Never | Search | Averaged | Union | Gate | Rule |
|---|---|---|---|---|---|---|---|
| every neighbour, random | +0.172 | +0.006 | 0.000 | 0.000 | −0.000 | +0.002 | +0.081 |
| generators only, random | +0.055 | +0.019 | +0.007 | +0.007 | +0.002 | +0.006 | +0.018 |
| after a generator, random | +0.044 | +0.041 | +0.038 | +0.037 | +0.037 | +0.036 | +0.050 |
| generators only, reactive | +0.055 | +0.019 | +0.001 | +0.001 | +0.001 | +0.002 | +0.018 |
| every neighbour, reactive | +0.172 | +0.006 | 0.000 | 0.000 | −0.000 | +0.002 | +0.081 |
| none, reactive | 0 | +0.053 | +0.001 | +0.002 | +0.018 | +0.003 | +0.051 |

- **Averaged and gate.** Both stay within 0.002 of the search in every variant, and every difference
  from it has p ≥ 0.08 (the smallest, gate with the overload on every neighbour and reactive operators, p = 0.080). The search's choice usually dominates the plausible causes, so mixing in the
  others changes little.
- **Union.** It matches the search when a cause is hidden. It pays for its pessimism when none is:
  +0.017 ± 0.011 against the search (p = 0.013), with 7.0 isolations per mission against 6.4.
- **Rule.** It does worse than the search when the overload strikes every neighbour (+0.081 ± 0.043,
  p = 0.005). It also does worse with no hidden cause (+0.049 ± 0.025, p = 0.004).
- **Replication of the registered finding of `isolation-repair.md`, on new worlds.** These comparisons
  were not registered as replications.
  - Generators only: the search beat never isolating by 0.018 ± 0.012 (p = 0.010) with reactive
    operators, and by 0.013 ± 0.017 (p = 0.10) with random operators.
  - Trigger outside the language: the search again did not beat never isolating, 0.003 ± 0.014
    (p = 0.61).

## Reading

None of these remedies would have changed the conclusions about the search. The registered
generator-only finding held clearly with reactive operators only.
