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

_Filled after the judgement run._

One cause of the bank ties two parts that the map already links (the cold-store response in Northgate Kitchens). It is kept as written.
