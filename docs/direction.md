# Errors about actions, or errors that flatter acting?

## Plan, written before the judgement (2026-12-23)

### Why this study

Three independent reviews of the paper (ICML format) agreed on the main weakness. The contrast
"errors about the world cost little, errors about one's own actions make planning worse than doing
nothing" is confounded:

- the only error about actions that we tested, a missing `rebound`, makes the simulator optimistic
  about acting, while the missing `storm` and `remote` make it pessimistic about acting;
- the strengths are not on a common scale;
- the bound in the paper, J(chosen) − J(nothing) ≤ b(nothing) − b(chosen), was never measured;
- the unit of generalisation is the system, and there were five.

The bound says that planning can do worse than doing nothing only when the simulator is more
optimistic about the chosen plan than about doing nothing. If that, and not "world against action",
is what matters, then an error about the world that flatters acting should also make planning worse
than doing nothing, and an error about actions that discourages acting should not.

### Design

- **Directions.** Each error is tested `missing` (the world has the cause, the simulator does not:
  the earlier studies) and `phantom` (the simulator has the cause, the world does not).
- **Errors and strengths.** `storm`, `remote` and `rebound` at levels 1, 2 and 3, with the
  strengths of the earlier studies (`research/wrong_simulator.py`, `LEVELS`).
- **Systems.** 29: the three generated environments, the IEEE 39- and 57-bus topologies
  (docs/generality.md), and the 24 systems written blind by outside agents
  (docs/meaningful-causes.md), used here for their maps only, without their hidden causes.
- **Planner.** Greedy Monte Carlo at sensor uncertainty 0.4, with no fitted rates: the planner's
  system is its usual estimate, so the only difference between arms is the hidden cause.
- **Arms per world.**
  - `waiting` never acts;
  - `naive` plans with the wrong belief: no cause when it is missing, the cause when it is a
    phantom;
  - `reference` plans with the true cause (the cause when missing, none when phantom).
  - Two extra arms never isolate: with no error, and with a missing `rebound` at level 3.
- **Audit of every decision.** When `naive` executes a plan, the plan and doing nothing are valued
  with 192 rollouts under its own simulator and under the same simulator with the true cause, with
  the same random numbers. Summed over the mission:
  - `optimism` = (believed gain of the plan over doing nothing) − (true gain) = b(nothing) − b(plan);
  - `size` = mean of |b| over the two plans: how wrong the simulator is, whatever the direction;
  - `isolations` executed.
- **Measures.** `harm` = naive − waiting (positive: worse than doing nothing); `regret` = naive −
  reference. Every interval treats **systems as the unit**: the mean over the worlds of each system,
  then a 95% t interval over the 29 systems.

### Marks

The direction of `storm` is not clear in advance (hardening lowers its hazard, but a storm also adds
failures no action prevents), so `storm` is reported in every table but enters no mark. Before any
run, a missing `rebound` and a phantom `remote` are classed as optimistic about acting; a phantom
`rebound` and a missing `remote` as pessimistic.

1. **No meaningful harm where the error is pessimistic about acting.** At level 3, for missing
   `remote` and phantom `rebound`, the upper end of the 95% interval of `harm` is below 0.010.
2. **Regret is larger in the optimistic direction.** At level 3, for `remote` and `rebound`,
   regret(optimistic direction) − regret(pessimistic direction), paired over systems, has a positive
   mean and a Holm-corrected p below 0.05 (two tests).
3. **Measured optimism predicts harm better than the size of the error.** Over every system and
   cell (3 errors × 2 directions × 3 levels × 29 systems), the Spearman correlation of `harm` with
   `optimism` is positive and exceeds its correlation with `size`; the 95% bootstrap interval of the
   difference, resampling systems 2,000 times, lies above zero.
4. **The headline, with systems as the unit.** For missing `rebound` at level 3, the 95% interval of
   `harm` over the 29 systems lies above zero.

Reported without marks: every cell with its isolations; the correlation over systems between harm
and isolations per mission at missing `rebound` 3; what never isolating costs with and without the
error; `harm`(optimistic) − `harm`(pessimistic) per error (added after the technical check, see
below).

### Re-observation (part `reobserve`)

The paper said that a planner which re-observes every six steps absorbs causes about the world. We
test it on the five systems of docs/generality.md with the three missing causes at level 3, deciding
every 6 steps or once at the start (`epoch_len` 24). Reported without a mark: regret against
`reference` for each interval, and once minus every 6 steps, systems as the unit. If re-observation
absorbs errors about the world, that difference is positive for `storm` and `remote`.

### Seeds and provenance

- Development and technical checks on 76000 to 76999 and 78000 to 78999.
- Judgement once, on 86000 to 86019 (20 worlds per system) and, for `reobserve`, 88000 to 88019.
- Each result file has a JSON record of its seeds, the commit and whether the code had changes not
  committed. This plan and the code are pushed to the public repository before the judgement, so
  the host records when they existed.

### What was seen before this plan was committed

The marks were written in the code before any run. Two technical checks then ran: one world on
76950 for three systems, to time the study, and one world per system on 76900 (part `check`). Their
numbers were seen. Nothing above changed after them, except:

- the decision to leave `storm` out of the marks, taken after the three-system timing run showed
  its audited error with opposite signs from what one would guess;
- the descriptive line `harm`(optimistic) − `harm`(pessimistic), added after the check showed that
  a missing `remote` has a large regret without harm, which mark 2 does not separate.

Both are labelled here so that they can be weighed accordingly.

## Results (judgement run once, 2026-12-23, commit 42ce3ed)

29 systems, 20 worlds each, 580 worlds; systems are the unit (mean ± 95% half-width over systems).
Files: [results/direction/judgement.csv](../results/direction/judgement.csv) and its JSON record.

| Cell, level 3 | Harm (naive − waiting) | Regret (naive − reference) | Measured optimism | Isolations per mission |
| --- | --- | --- | --- | --- |
| missing `rebound` (flatters) | +0.0128 ± 0.0184 | +0.0369 ± 0.0199 | +0.044 | 0.81 |
| phantom `remote` (flatters) | **+0.0390 ± 0.0148** | +0.0692 ± 0.0069 | +0.195 | 5.81 |
| phantom `rebound` (discourages) | −0.0241 ± 0.0064 | +0.0061 ± 0.0081 | 0.000 | 0.00 |
| missing `remote` (discourages) | −0.0377 ± 0.0087 | +0.1455 ± 0.0222 | +0.004 | 1.08 |
| missing `storm` | −0.0116 ± 0.0053 | +0.0153 ± 0.0052 | +0.034 | 1.13 |
| phantom `storm` | −0.0028 ± 0.0106 | +0.0274 ± 0.0055 | +0.018 | 0.52 |

With no error, planning minus waiting: −0.0301 ± 0.0110.

- **Mark 1 met.** Both errors that discourage acting leave planning better than doing nothing.
- **Mark 2 not met (1 of 2).** Regret is larger in the flattering direction for `rebound`
  (+0.031 ± 0.014, Holm p = 0.0001) but not for `remote` (−0.076 ± 0.019): missing links cost more
  regret than phantom ones. Descriptive line (added after the check): harm(flattering) −
  harm(discouraging) is +0.077 ± 0.015 for `remote` and +0.037 ± 0.020 for `rebound`.
- **Mark 3 met.** rho(harm, optimism) = +0.51, rho(harm, size) = +0.10, difference 95% [+0.35, +0.48].
- **Mark 4 not met.** Missing `rebound` 3 over 29 systems: +0.013 ± 0.018.

Not planned, labelled as such:

- A phantom `remote` hurts on 26 of 29 systems (all 24 bank systems, supply chain, cloud) and helps
  on the enterprise network and both grids. A missing `rebound` hurts on the enterprise network and
  both grids (+0.11 to +0.19) and not on the bank (−0.002 on average), where the planner isolates
  about once per mission. rho(harm, isolations per mission) over systems = +0.65.
- In each of the 62 system cells with harm above 0.01 the measured optimism is positive; in the 203
  cells where it is not positive, harm never exceeds 0.007. Single worlds are noisier: a third of
  the worlds with harm above 0.02 have non-positive measured optimism.
- A planner forbidden to isolate matches `reference` under missing `rebound` 3 (+0.0003 ± 0.0008)
  and loses only +0.0064 ± 0.0085 to planning with no error.

### Re-observation (seeds 88000 to 88019, five systems, no mark)

Regret against `reference`, once minus every 6 steps: `storm` −0.0054 ± 0.0079, `remote`
−0.0194 ± 0.0194, `rebound` −0.0007 ± 0.0375. Not positive for `storm` or `remote`, so the claim
that re-observation absorbs errors about the world is not supported; the paper withdraws it.

### Added after the second round of reviews (post hoc)

- Mark 3 is weaker than it looks. Measured optimism is the believed gain minus the gain under the
  true mechanism, and that true gain is itself an estimate of harm: −true gain correlates with harm
  at 0.83. Against |optimism| instead of size, rho is 0.30 (signed: 0.51). Within one mechanism and
  direction rho ranges from 0.07 to 0.83; at world level it is 0.28. The planner's own believed gain
  does not predict harm (rho −0.17). 90 of the 522 cells have optimism exactly 0 (no action).
- Isolating is worth more than 0.01 (no error, never isolating minus planning) on only three systems:
  `ieee39` +0.084, `ieee57` +0.078, `cybersecurity` +0.044. On the other 26 it is worth nothing,
  so most systems cannot test errors about isolation. This led to docs/isolation-repair.md.
- Phantom `remote` 3 helps on average on the five earlier systems (−0.026); its harm rests on the
  24 written systems.

### Added after the third round of reviews (post hoc)

- Given the true gain, the optimism adds nothing: the partial Spearman correlation of harm and
  optimism given −true gain, over the 522 cells, is −0.13 (95% bootstrap interval over systems −0.26
  to 0.04); with the size of the error also controlled for, −0.12. Mark 3 checks the audit; it does
  not show that optimism predicts harm.
