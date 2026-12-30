# What is the harm made of?

Not registered in advance, and written after the results of [`blind-caution.md`](blind-caution.md) were
known. Code: [`research/harm_parts.py`](../research/harm_parts.py). Results:
[`results/harm-parts/`](../results/harm-parts/) (evaluation on commit eca49e5, seeds 98000–98019).

## Questions

A review of the paper asked three things that the recorded losses could not answer:

1. The mission loss adds failures, lost service and spending. Which of them make planning worse than
   doing nothing?
2. The paper bounds how much an executed trajectory can reveal about a fear the plan acts on. How large
   is that bound in our worlds?
3. What does caution cost when the feared links are real?

## Design

- **Worlds.** The 640 worlds of the blind-caution study: 32 systems, 20 worlds each, the same seeds.
- **Conditions.** The seven of that study, at full strength, and one new: *known remote*. The links
  exist and the planner believes in them. Its simulator is that of the phantom remote.
- **Planners.** search, start, probe, price 0.005, price 0.01, never, and doing nothing.
- **Check.** Every loss the two studies share must be equal. Of 31,360 compared, the largest gap is 0.
- **Unit.** Systems. Intervals are 95%.

## Parts of the harm

Search minus doing nothing, in mission loss:

| Systems | Condition | Failures and lost service | Spending | Total |
|---|---|---|---|---|
| eight | no error | −0.154 ± 0.086 | +0.073 ± 0.021 | −0.082 ± 0.066 |
| eight | missing rebound | +0.026 ± 0.045 | +0.071 ± 0.021 | +0.096 ± 0.049 |
| written | no error | −0.068 ± 0.012 | +0.039 ± 0.005 | −0.028 ± 0.008 |
| written | phantom remote | −0.052 ± 0.008 | +0.101 ± 0.003 | +0.050 ± 0.007 |

- **The missing rebound cancels the protection.** The search pays and gets no detectable protection. A
  planner that never isolates has less failure and lost service than the search, by 0.134 ± 0.066.
- **The phantom remote makes the protection too expensive.** The planner still protects the system, and
  spends two thirds of its budget to do so.
- **The second harm depends on the weight of spending** (0.15 in the loss). For the same plans, planning
  is worse than doing nothing only above a weight of about 0.076. For the missing rebound it is
  detectably worse already at 0.05. A planner given another weight would choose other plans.

## Size of the bound

The bound sums the hazard by which the two worlds differ, along the executed trajectory. For a phantom
remote and the search:

| Systems | Links of the isolated components, per period | Same links, over the mission | All phantom links, mission |
|---|---|---|---|
| eight | 0.13 | 8.1 | 23.0 |
| written | 0.09 | 3.1 | 5.5 |

A probability cannot differ by more than 1. The bound is informative for one period of isolation and says
nothing about a whole mission, where components are released.

Over the mission we have only the experiment. The probe stopped before the last period in 30% of the
worlds of the written systems when the links did not exist and in 36% when they did (difference
−0.065 ± 0.040), and in 32% and 31% on the eight (+0.013 ± 0.102). It did not stop more often where its
fear was false.

## Cost of caution when the feared links are real

Loss minus that of the search:

| Planner | Eight systems | Written systems |
|---|---|---|
| probe | +0.028 ± 0.020 | +0.020 ± 0.008 |
| price 0.005 | +0.002 ± 0.009 | +0.006 ± 0.006 |
| price 0.01 | +0.018 ± 0.014 | +0.026 ± 0.008 |
| never | +0.060 ± 0.029 | +0.073 ± 0.016 |

There planning beats doing nothing by 0.089 ± 0.044 and 0.211 ± 0.016.

## Limits

- Made after the results, on worlds already used, so it explains them and does not confirm them.
- The bound was not computed for a storm, whose strikes are part of the exogenous randomness.
