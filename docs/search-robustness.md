# When does the search over simple causes stop repairing the simulator?

## Plan, written before the judgement (2026-12-23)

### Why this study

The reviews of the paper found the repair result close to circular. The search's language contains
the true `rebound` exactly (`isolated -> any neighbour -> any node`), and the past incidents come
from operators who isolate and restore failed nodes at random, which makes the effect of isolation
easy to identify. The search had also never been tested on a cause outside its language, and its
rate of false discoveries with no hidden cause was not reported.

### Design

- **Hidden cause.** Missing `rebound` at level 3 (the case where trusting the map does worst),
  except where stated.
- **Systems.** The 29 systems of docs/direction.md, greedy Monte Carlo at sensor uncertainty 0.4,
  no fitted rates.
- **The search** is the one of the paper (`research/incidents.py`, `search`), allowed the families
  `storm` and `remote` but never `rebound`, as before.
- **Variants.**
  1. *Best case*: twenty incidents, random isolations, full language (the earlier setting).
  2. *Exact cause removed*: the same incidents, without the sentences
     `isolated -> any neighbour -> ...`.
  3. *Cause outside the language*: the hidden overload acts on nodes exactly two links from the
     isolated node, never one, with the same total hazard as `rebound` 3. No sentence says this;
     `isolated -> everyone` is the closest.
  4. *Targeted isolations*: operators isolate the failed nodes with the most working neighbours.
  5. *No actions in incidents*: operators never act, so nothing shows what isolation does.
  6. *Ten incidents* and 7. *five incidents*.
  8. *No hidden cause*: the world has none; any cause found is a false discovery.
- **Arms per world.** `waiting`, `naive` (no cause), `reference` (the true cause) and `search`
  (the cause found).
- **Measures, systems as the unit.** `search − reference`, `search − waiting`, and the share
  recovered, Σ(naive − search) / Σ(naive − reference) over systems. Also the share of worlds where
  the search found the exact sentence, and where it found nothing.

### Mark

One mark, on the case the reviews asked for: **with the cause outside the language (variant 3),
the search recovers at least half of what trusting the map loses** (share recovered ≥ 0.50).
Everything else is reported as measured, with no mark.

### Seeds and provenance

Development and technical checks on 77000 to 77999. Judgement once on 87000 to 87019 (20 worlds
per system). The result file has a JSON record of its seeds and commit. This plan is pushed before
the judgement.

### What was seen before this plan was committed

Two technical checks: one world on 77950 for two systems, which showed that the search still had
the `rebound` family and so found it when its sentence was removed (fixed: the family is now
excluded, as in the earlier studies), and one world per system on 77900 (part `check`). Their
numbers were seen. The mark and the variants were written before the second check and did not
change after it.

## Results (judgement run once, 2026-12-23, commit 42ce3ed)

29 systems, 20 worlds each, `rebound` at level 3; systems are the unit. Files:
[results/search-robustness/judgement.csv](../results/search-robustness/judgement.csv) and its JSON
record. Trusting the map loses +0.0431 ± 0.0204 to `reference` (+0.0535 ± 0.0235 with the cause
outside the language).

| Variant | Search − reference | Search − waiting | Recovered | Exact cause found | Nothing found |
| --- | --- | --- | --- | --- | --- |
| best case | +0.0002 ± 0.0002 | −0.0297 ± 0.0072 | 1.00 | 0.99 | 0.00 |
| exact cause removed | +0.0053 ± 0.0065 | −0.0246 ± 0.0088 | 0.88 | 0.00 | 0.00 |
| cause outside the language | +0.0104 ± 0.0045 | −0.0194 ± 0.0084 | 0.80 | 0.00 | 0.00 |
| targeted isolations | +0.0012 ± 0.0012 | −0.0287 ± 0.0072 | 0.97 | 0.94 | 0.00 |
| no actions in incidents | +0.0444 ± 0.0215 | +0.0145 ± 0.0208 | −0.03 | 0.00 | 0.61 |
| ten incidents | +0.0000 ± 0.0000 | −0.0299 ± 0.0072 | 1.00 | 1.00 | 0.00 |
| five incidents | +0.0000 ± 0.0000 | −0.0299 ± 0.0072 | 1.00 | 0.99 | 0.00 |
| no hidden cause | +0.0007 ± 0.0008 | −0.0338 ± 0.0087 | – | 0.00 | 0.85 |

**Mark met:** with the cause outside the language, the search recovers 0.80 of the loss (at least
0.50 required). The search fails when the incidents contain no action. With no hidden cause it
chooses a cause in 15% of worlds (`failed -> what feeds it -> any node` 29, `remote` 29,
`failed -> any neighbour -> any node` 8, `failed -> what it feeds -> any node` 2, out of 580), at a
cost of +0.0007 ± 0.0008.
