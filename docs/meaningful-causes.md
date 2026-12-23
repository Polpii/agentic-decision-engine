# Hidden causes with a meaning

**Question.** The [wrong-simulator study](wrong-simulator.md) found that a systematic search repairs
most of what a simulator leaves out, but its hidden causes were drawn at random, so knowing what the
parts *are* could not help. Here the systems and their hidden causes are written in words by agents
that never saw this code. Once the search has learned what it can from past incidents, is there room
left for a reader who understands the words?

Part A, run now, uses no language model. It decides whether part B, a reader, is worth running.

## Plan, written before any simulation (2026-12-21)

### The bank of systems

Six fresh agents each received [the brief](scenario-brief.md), with an output form added, and two
domains: water and hospitals, cloud and payments, food and medicines, grid and transit, factories
and ports, telecom and airports. Each wrote four systems of 16 to 32 parts and 3 to 6 hidden causes,
giving each cause a shape, a frequency and a severity in words. They were told not to open any file
and used no tool. Their answers are kept unchanged in
[research/meaningful/systems](../research/meaningful/systems).

**Limit known in advance.** The agents are the same family of model as the assistant that built the
search, so their causes may suit it. They saw neither the search nor its language.

### From words to a simulation

These rules were fixed before the first simulation and do not change.

- **The map.** Each part is a node and each dependency a link. A node's kind is the first word of its
  id (`pump-station-2` is a `pump`), as an asset register would record a type. Parameters are drawn
  once per system: criticality 0.3 to 0.9, hazard 0.002 to 0.008, vulnerability 0.8 to 1.2,
  recovery 0.05 to 0.15; each link spreads a failure with probability 0.1 to 0.3 and carries 0.3 to
  0.7 of the dependency.
- **The hidden causes**, by shape:

| Shape | Becomes | Strength |
|---|---|---|
| together | A group struck at once | Chance per step: rare 0.006, occasional 0.02, frequent 0.06. Hazard when struck: mild 0.6, serious 1.2, severe 2.4 |
| chain | Hazard from the first part, while it is down, on the others | mild 0.1, serious 0.25, severe 0.5, times 0.5, 1 or 1.5 for rare, occasional, frequent |
| response | Hazard on the others while the first part is isolated | mild 0.05, serious 0.15, severe 0.4, times the same factors |

A world has all the causes of its system at once. A mission starts with one failure per 15 parts
(at least two), chosen by the seed.

### Arms

| Arm | Plans with |
|---|---|
| waiting | Nothing is done |
| naive | The map alone |
| search | The map, rates fitted to twenty past incidents, and the causes a forward search adds |
| informed | The map, fitted rates and the true causes |

The **search** is the one from the wrong-simulator study, made able to find several causes, since
every system here has several. It adds the candidate that most improves the held-out log-likelihood
of past incidents, fitted on top of those already chosen, while the gain clears the same bar as
before (3 plus the log of the number of candidates), up to four causes. Candidates are the three
families and every sentence of the language: what a part does (fails, is isolated, is restored), to
whom (itself, what it feeds, what feeds it, a neighbour, anyone, the same kind) and which kind feels
it.

### Marks

Units are systems: each system's worlds are averaged first, and intervals are 95% t-intervals over
systems.

1. **The causes matter** if `naive` loses more than `informed`, interval above zero.
2. **There is room for a reader** if `search` still loses more than `informed`, interval above zero.

If mark 2 is not met, the search already does what a reader could, and part B is not run on these
systems.

### Seeds

A code check on 92900, development on 92000 and 92001, judged once on 93000 to 93009, ten worlds per
system. Nothing else in the project uses 92000 to 93999.

## Part B, a reader (fixed now, run later)

A language model of another family than the authors reads each system in words, with what each part
is and what it depends on, and proposes up to six hidden causes in the same form. It sees no
incident. Each proposal becomes a candidate whose strength is fitted to the incidents, and enters the
forward search beside the language. The held-out test still decides what is kept.

- **reader** passes if it loses less than `search` on the judged worlds, 95% interval over systems
  above zero.
- Prompts are developed on seeds 92000 to 92999 only. The judgement uses the same worlds as part A,
  so the arms are paired.
- What the reader proposes is also scored directly: the share of true causes whose parts it names.

# Results

Judged once on 2026-12-21: 24 systems, 240 worlds, ten per system. Extra loss above `informed`,
per system, with 95% t-intervals over systems:

| Arm | Extra loss | 95% interval |
|---|--:|--:|
| waiting | +0.0313 | +0.0219 to +0.0407 |
| naive | **+0.0008** | −0.0027 to +0.0043 |
| search | +0.0053 | +0.0012 to +0.0095 |

- **Mark 1 is not met.** Read at the strength their authors gave them, the hidden causes cost a
  planner that ignores them almost nothing. Knowing them exactly would gain 0.0008.
- **Mark 2 is met, for the wrong reason.** What separates `search` from `informed` is not a cause
  left unfound: the search does worse than ignoring the causes altogether, by 0.0045 (interval
  0.0000 to 0.0090). It adds about one cause per world, mostly a generic group of parts that failed
  together in the twenty incidents (in 116 of 240 worlds), and planning with it costs more than it
  saves.
- **A reader has nothing to win here.** Its ceiling is what perfect knowledge of the causes gains,
  0.0008, which is not distinguishable from zero. Part B could at best help the search avoid its own
  mistakes, which ignoring the causes already does. By the letter of the plan part B may run, but it
  could not show what it was meant to show, so it is not worth running on these systems.

## Exploratory, after the judgement

These two runs were decided after seeing the result. They use no new seeds and change no mark.

| Question | Run | Answer |
|---|---|---|
| Where does the search lose? | Rates fitted to the incidents, no extra cause, on the judged worlds | Fitting rates costs +0.0011 (−0.0021 to +0.0044) over `naive`. The added causes cost +0.0034 (−0.0001 to +0.0069) on top. |
| Were the causes simply too weak? | Every hazard three times stronger, on the development worlds | `naive` still loses only +0.0044 (−0.0053 to +0.0141). `search` still does worse, +0.0127 above `informed`. |

## What we take from this

- **Before asking whether a model can find a hidden cause, check that knowing it changes a
  decision.** Here it hardly did. The planner isolates about once per mission on these systems, so
  the response causes, which fire only when one named part is isolated, are rarely triggered. An
  earlier version of this page said that re-observing every six steps absorbs causes about the
  world; the [direction study](direction.md) tested that and did not support it. What predicted harm
  there was whether an error flatters the plans the planner picks.
- **Learning from few incidents can do harm.** With twenty incidents, the search's held-out test
  admitted causes that made decisions worse. A cause should be judged on what it does to decisions,
  not only on how well it predicts failures.
- **The next fair test of a reader** needs hidden causes that change decisions: errors about what
  actions do. That is a new study with a new plan.

## Limits

- The authors are one family of model, the same as the assistant that built the search.
- Strength comes from words through a fixed table. Other readings of "rare" or "severe" would give
  other numbers, though three times stronger changed nothing.
- Parameters of the maps are drawn, not measured. One uncertainty level, 24 steps, one planner.
- One cause of the bank ties two parts that the map already links (the cold-store response in
  Northgate Kitchens). It is kept as written.
