# When the simulator is wrong

**Question.** A planner trusts a simulator that leaves out a cause of failures. How much does that
cost, how much can classical learning win back from past incidents, and is there anything left for a
language model?

The [value study](value-study.md) found almost nothing for a model to add. There, the planner knew
the form of the dynamics. Real simulators always leave something out, so this study removes that
advantage. Part 1 uses no language model. It decides whether part 2 is worth running.

## Plan, written before any result (2026-12-20)

### What the simulator leaves out

The true world gets one extra cause of failures, at three levels. The planner is not told.

| Error | In the true world | Real counterpart |
|---|---|---|
| `storm` | Three hidden groups of five nodes are each struck at random, and their members tend to fail together | Weather, a shared supplier, a shared library version |
| `remote` | Failures also travel along links that are not on the map | Undocumented dependencies |
| `rebound` | Isolating a node pushes its load onto its neighbours, which then fail more often | Load shifting after a protective action |

Levels of `storm` and `remote` are set on development seeds so that the extra cause explains about
10%, 25% and 50% of failures when nobody intervenes. Levels of `rebound` are set by its strength,
because it only exists when someone acts.

### What planners may learn from

Twenty past incidents on the same system, of 24 steps each, with the true timeline of failures and
the actions taken, as a good incident review would give. During a mission they see only the usual
noisy sensors.

### Arms

All use the same greedy search, policy gate and world. Only the simulator behind the search differs.

| Arm | Its simulator |
|---|---|
| `waiting` | None, it never acts |
| `naive` | The usual one |
| `calibrated` | The usual one, with a failure rate per node fitted to the incidents |
| `unforeseen` | `calibrated`, plus the best of the two error families that are **not** the true one, or none |
| `library` | `calibrated`, plus the best of the three families, or none |
| `informed` | `calibrated`, plus the true extra cause with its true strength |

`library` is a classical method whose author foresaw the error. `unforeseen` is the same method when
nobody did. The distance from `unforeseen` to `informed` is the room for a model that can think of
causes nobody listed.

### Marks

Differences are paired by world. Units are (environment, seed) pairs, with 95% intervals.

1. **The error matters** if `naive` loses at least 0.010 to `informed` at the highest level of at
   least one error, with an interval above zero.
2. **There is room for a model** if `unforeseen` loses at least 0.005 to `informed` for at least one
   error and level, with an interval above zero after Holm correction over the nine cases.

If either mark fails, part 2 is not run. If `library` closes the gap, the conclusion must say so: a
list of known causes is then enough whenever the cause is on the list.

### Seeds

Development 70000 to 70999, judged once on 80000 to 80039. Part 2 is developed on 71000 to 71999 and
judged once on 90000 to 90039.

## Part 1b, written after the development runs of part 1 and before its judgement was known

`unforeseen` only knows two families, which makes it easy to beat. A fairer classical rival tries
every cause of a small language: *nodes that are (failed, isolated, being restored) raise the failure
rate of (themselves, what they feed, what feeds them, any neighbour, nodes of the same kind, layer or
group, everyone), for all targets or for one kind of node*. It keeps the cause that best predicts
held-out incidents, and asks for more evidence because it tries many.

The arm `search` chooses among this language and the two families of `unforeseen`. It is judged once
on seeds 81000 to 81039, with the marks of part 1.

**Mark 3. There is still room for a model** if `search` loses at least 0.005 to `informed` in at least
one case, with an interval above zero after Holm correction. Only such cases may be used in part 2.

## Part 2, only if both marks are met

The model receives the map, the incidents and the misfit of the usual simulator. It proposes an extra
cause from a small language of mechanisms, code fits its strength and keeps it only if it predicts
held-out incidents better. The model never chooses actions and never writes a number.

It must be compared with `unforeseen`, with `library`, and with a search that tries mechanisms of the
same language at random with the same number of trials. Without that last arm, a gain could come from
the language and not from the model.

# Results

## Real outages pair beyond the nearest substation

Before trusting invented errors, we looked for them in public records: 20,566 automatic outages of
transmission lines of the Bonneville Power Administration from 1999 to 2025
(`python research/real_outages.py`). Pairs of outages were counted when they came close in time, and
chance was removed by moving the records to other years at the same season.

| Outages of two different lines | Pairs beyond chance on lines without a common substation |
|---|--:|
| Within the same minute | 24% |
| One minute to one hour apart | 76% |
| The same, without the 1% of days with most outages | 66% |

A simulator that spreads failures only to lines that share a substation cannot produce these pairs.
Power-flow redistribution and common causes such as weather can, and the records do not separate
them. Substations are read from the names of lines, so a shared one can be missed, and pairs give much
weight to large events. The records do not say which protective actions were taken, so they say
nothing about `rebound`.

A later check (`python research/real_outages_checks.py`, exploratory, written after reviews) measured
the distance on the substation graph built from all line names, and also estimated chance by moving
records by whole weeks, which keeps the time of day. Of the pairs one minute to one hour apart, 24%
[19, 31] share a substation, 16% are one line apart, 18% two, and 42% [34, 49] three or more or
unconnected (95% intervals over years); within the same minute, 76% share a substation. The week
shifts give the same shares within a point.


## Part 1: the error matters, and a method that foresaw it copes

1,200 missions per arm. Mean loss, lower is better. "Share" is the share of failures
due to the extra cause when nobody acts.

| Error, level | Share | Waiting | Naive | Unforeseen | Library | Informed |
|---|--:|--:|--:|--:|--:|--:|
| none | 0% | 0.307 | 0.269 | 0.277 | 0.277 | 0.277 |
| storm 1 | 12% | 0.323 | 0.289 | 0.292 | 0.293 | 0.292 |
| storm 2 | 24% | 0.360 | 0.334 | 0.339 | 0.335 | 0.333 |
| storm 3 | 45% | 0.456 | 0.451 | 0.453 | 0.445 | 0.442 |
| remote 1 | 8% | 0.330 | 0.293 | 0.296 | 0.297 | 0.290 |
| remote 2 | 24% | 0.399 | 0.363 | 0.361 | 0.356 | 0.346 |
| remote 3 | 49% | 0.536 | 0.523 | 0.520 | 0.492 | 0.474 |
| rebound 1 | – | 0.307 | 0.317 | 0.334 | 0.279 | 0.280 |
| rebound 2 | – | 0.307 | 0.346 | 0.370 | 0.279 | 0.277 |
| rebound 3 | – | 0.307 | 0.370 | 0.350 | 0.292 | 0.276 |

- **Mark 1 is met.** At the highest level, `naive` loses 0.093 ± 0.026 to `informed` for `rebound`
  and 0.049 ± 0.019 for `remote`. For `storm` the difference is not reliable.
- **Mark 2 is met.** `unforeseen` loses 0.054 to 0.093 for `rebound`, 0.045 for `remote` 3, and less
  for `remote` 2 and `storm` 3 (all p < 0.05 after correction).
- **A wrong belief about one's own actions costs most.** With `rebound`, the planner does worse than
  doing nothing: by 0.039 ± 0.018 at level 2 and 0.063 ± 0.022 at level 3. Nearly all of this comes
  from cybersecurity, where plans isolate most.
- **Learning with the wrong causes can hurt.** Fitting failure rates to the incidents without the
  true cause made `rebound` worse than not learning at all (0.385 against 0.346 at level 2). Even
  without any extra cause it cost 0.007 ± 0.006.
- **`library` closes most of the gap.** None of its nine differences with `informed` is reliable after
  correction. The largest is 0.018 ± 0.013, for `remote` 3. It
  recognised `rebound` in 345 of 360 worlds.

## Part 1b: a systematic search does most of what a model was meant to do

1,200 new missions per arm. What each arm loses to `informed`:

| Error, level | Unforeseen | Search |
|---|--:|--:|
| rebound 1 | 0.052 ± 0.015 | -0.000 ± 0.004 |
| rebound 2 | 0.076 ± 0.017 | -0.002 ± 0.004 |
| rebound 3 | 0.073 ± 0.019 | 0.016 ± 0.013 |
| remote 1 | -0.001 ± 0.010 | 0.004 ± 0.010 |
| remote 2 | 0.017 ± 0.012 | 0.014 ± 0.010 |
| remote 3 | 0.055 ± 0.017 | **0.047 ± 0.016** |
| storm 1 | 0.004 ± 0.005 | 0.005 ± 0.005 |
| storm 2 | 0.006 ± 0.007 | 0.004 ± 0.006 |
| storm 3 | 0.011 ± 0.008 | 0.012 ± 0.009 |

**Mark 3 is met by one case, `remote` 3.** It is the only one still reliable after correction.

That case does not justify a language model. Its missing links join nodes drawn at random, so nothing
in their names or roles hints at them. They can only be read from the timeline, which is what the
classical learner of `library` does.

## Conclusion

- Trusting a wrong simulator can be worse than doing nothing, above all when it is wrong about the
  side effects of one's own actions.
- With twenty well-documented incidents, a search over 160 to 178 simple causes, with held-out
  incidents as the judge, repairs this without any language model. A study that shows a model
  correcting a simulator should include such a search.
- Part 2 is **not** run as planned. In these worlds a model has no knowledge to bring, because the
  causes are arbitrary. Its possible advantage is knowing what things are: that two sites share a
  river, or that two products use the same library.

A fair test of that advantage needs causes with a meaning, written by people who have not seen this
code, on systems described in words, and the same search as the rival. That is a new study with a new
plan.

## Limits

- The author of the search also wrote the errors, and the language contains `rebound` exactly. Causes
  written by others would be harder for it.
- Incident timelines are complete and exact here. Real ones are not.
- One uncertainty level (0.4), one size (32 nodes), one planner. A later replication with three
  planners, three noise levels and two IEEE grid topologies is in [generality.md](generality.md).
- `informed` knows the extra cause, not the other parameters, so an arm can do slightly better.
- The real records show that failures leave the map. They do not show what this costs.
