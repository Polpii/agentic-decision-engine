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
