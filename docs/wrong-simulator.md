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
