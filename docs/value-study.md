# What could a language model add?

Before training or paying for a model, we measured how much a better one could gain. In this
simulator the answer is: very little for decisions. A small
model that explains audits added nothing to sentences written by code. No model was added to the
product.

All numbers are mission losses, lower is better, with 95% intervals over worlds. Sections 1 to 3 can
be reproduced with `python research/value_of_information.py PART`, and their raw missions are in
[results/value-study](../results/value-study).

## 1. Choosing better actions

The engine's planner works with simplified beliefs. We replaced them with near-ideal inference:
worlds sampled from everything the sensors have shown, with the exact model that generates them.
The same greedy search then picks the plan. 180 missions, `planner`.

| Who decides | Loss | Against greedy Monte Carlo |
|---|--:|--:|
| Nobody, no intervention | 0.304 | +0.034 ± 0.015 |
| Greedy Monte Carlo, as in the product | 0.270 | |
| Same search, near-ideal inference | 0.263 | -0.007 ± 0.011 |
| Same, limited to the 20 nodes that a model is shown | 0.268 | -0.002 ± 0.011 |
| Clairvoyant, knows the true state and parameters | 0.243 | -0.027 ± 0.012 |

A model that chooses actions from the same request could match greedy search, but hardly beat it.
Greedy search needs no model. This bounds planners that act as if each decision were the last. One
that plans several decisions ahead could do better, and is a question for classical methods first.

The sampler was checked on 72 development missions: the true loss falls evenly among the sampled
ones, with a mean error of at most 0.005.

## 2. Reading incident reports

Text could bring information that sensors lack. So we gave the engine true facts before every
decision, as a perfect reader would. The rule set before the run: go on only if naming 3 failed
nodes, or the state of 8 random nodes, gains at least 0.01 reliably. 360 missions, `facts`.

| Facts given | Change in loss |
|---|--:|
| 3 failed nodes | -0.011 ± 0.007 |
| 8 random nodes | -0.006 ± 0.004 |
| 8 most uncertain nodes | -0.014 ± 0.005 |
| 6 failed nodes, the author is wrong 20% of the time | -0.006 ± 0.004 |
| All 32 nodes | -0.022 ± 0.007 |

That passes, narrowly, for authors who are never wrong (also with the 97.5% intervals that two
chances to pass require). Realistic reports contain hearsay, old news
and mistakes. Scored decision by decision on 180 missions (`reports`), a perfect reader of such
reports gains **0.004 ± 0.002**, and this way of scoring overstates the value, as section 3 shows.
Authors limit the value here, not reading. With 3 failed nodes named, the gain falls from 0.017 to
0.008 when authors are wrong 5% of the time, and to nothing at 25%.

The error rates of authors are assumptions: 5% for what they saw, 25% for hearsay, 30% hearsay.

## 3. Asking the operator

Buttons need no model: the engine asks about the two nodes whose state would change its plan the
most. On development missions, scored decision by decision, this gained 0.009 ± 0.004. The rule for
building it was a gain of at least 0.005 over whole missions, on new worlds, with an operator who
does not know in 20% of cases and is wrong in 5% of the rest. 360 missions, `operator`.

| Before every decision | Change in loss |
|---|--:|
| Two questions | -0.002 ± 0.004 |
| Two inspections of the same nodes | +0.011 ± 0.001 |

It failed, so it was not built. Scoring one decision at a time assumes that nothing is done later.
In a mission, sensors deliver much the same information a few steps later and the engine corrects
itself.

## 4. Explaining an audit

This role is judged on its text. The contract keeps figures safe: a model writes `{F3}`, code puts
the value in, and code refuses typed figures, misplaced citations and missing severe findings. The
marks were set before the test: 95% of answers valid within three tries, and 90% of findings
without an unsupported statement.

An untrained open model of 4 billion parameters (Qwen3.5-4B) failed both on 24 development requests.

- 5 answers were valid with our prompt, and 9 with a second prompt.
- In those 9, about 15 to 18 of 43 findings said something the facts do not support, such as a wrong
  link between two nodes. The count comes from an AI assistant that already knew another estimate, so
  it is neither blind nor a human reading. It is far from the mark either way.
- The wording of one fact contained a figure that the contract then refused. This is corrected. It
  explains some refusals, but not the unsupported statements.

**Second version.** The request now gives the routes and actions that the model had to guess
([details](audit.md#what-the-auditor-receives)). The marks did not change, but the task did, so the
two versions cannot be compared.

| Same untrained model, up to three tries | Valid answers |
|---|---|
| 48 development requests, plain prompt | 8 (17%) |
| 48 development requests, three worked examples in the prompt | 47 (98%) |
| 48 development requests, three examples and three short rules | 46 (96%) |
| 100 validation requests, three examples and three short rules | 96 (96%) |

The examples are the model's own answers to training requests, shortened by code where a sentence was
false. The first mark is within reach without training. The text is the problem. On the validation requests:

- With names and citations masked, the 586 sentences have 25 shapes, and four of them cover 90%.
- 35 of 460 titles contradict the scale given in the prompt, for example "moderate" for 69%.
- 15 findings recommend an action on a node that is not on the route they describe.

So up to 11% of the findings have a fault that code can count, and a template filled by code would
have none. The judgement was not run, and no model was trained for this. The fixed sentences stay, and
now also name the strongest route.

## What we take from this

- Measure the ceiling first. These runs took about an hour on one computer and replaced a training
  project.
- Small samples mislead. The first 36 missions suggested that near-ideal inference gained 0.029. On
  180 new ones it was 0.007.
- The conclusions hold for these simulated environments, where the planner knows the form of the
  dynamics. Real systems are messier, and a model may have more to add there.
