# The attacker: finding the worst pair of entry points with few simulations

This study answers the attacker row of [the audit plan](audit.md#planned-agents): *given a fixed
budget of simulations, can a search find a more damaging pair of entry points than the obvious
baselines find with the same budget?* No model takes part. Following the project's rule — if a
simple search does as well, the search stays and an agent would only explain the result — we build
the search first and ask whether it is worth its complexity.

The code is [`src/adie/audit/attacker.py`](../src/adie/audit/attacker.py); the runner is
[`research/attacker_study.py`](../research/attacker_study.py). The marks below were **frozen on
2026-12-20, before the judgement run.**

## The attack and the damage

An attack starts on the chosen entry points and spreads through the declared links, with the same
dynamics as a mission and with spontaneous failures switched off, so everything lost is lost to the
attack (see [`attack.py`](../src/adie/audit/attack.py)). The damage of a pair is the service lost,
weighted by criticality and averaged over 24 steps. All methods share one simulator per system.

## The methods, all at one budget

The budget is `n * 80` rollouts for a system of `n` nodes — tight: the audit's own single-entry pass
alone spends far more. Each method returns **one** pair.

| Method | What it does |
|---|---|
| **attacker** | Measures the singles cheaply, proposes candidate pairs by a coverage proxy (a pair scores well when its two entry points reach *different* critical nodes, so the pool reaches past the strongest singles), then runs a successive-halving tournament that keeps the better half and doubles its simulations each round. |
| **two_best** | The two entry points that lose the most on their own. |
| **greedy** | The best single entry point, then the node that adds the most damage beside it. |
| **random** | The worst-looking of sixteen random distinct pairs. |

## How it is judged

Each method chooses its pair under the budget. Then **all four pairs are measured together on
`CONFIRM = 6000` fresh random numbers** (a channel no method used), so they are compared on common
random numbers and the comparison is about the pair each method chose, not the estimation noise left
in its own search. For each system we record the confirmed damage of every method's pair.

Development: the 54 systems from seeds `60000+` (3 domains × 3 sizes × 6). Judgement: **seeds 6000
to 6039**, which nothing else in the project uses — 40 systems balanced across the three domains and
the sizes 24, 32, 48.

## The marks (frozen)

The attacker **passes against a baseline** when, across the 40 judged systems, the 95% bootstrap
interval of the paired difference (attacker − baseline) lies entirely above zero. The study
**passes** when the attacker passes against all three baselines. We also report a Holm-corrected
Wilcoxon signed-rank p over the three comparisons.

## What development showed (not the judgement)

On the 54 development systems, at the frozen budget:

| Comparison | mean (attacker − baseline) | 95% CI |
|---|---|---|
| vs two_best | +0.0062 | [+0.0030, +0.0099] |
| vs greedy | +0.0026 | [+0.0009, +0.0046] |
| vs random | +0.0907 | [+0.0736, +0.1092] |

The attacker also spent **fewer** rollouts on average (≈2580) than the baselines (≈2770), because
its tournament converges early — so it wins while simulating less.

**The budget matters, and we say so plainly.** On development, a sweep showed the attacker's edge
over greedy is an edge *at a tight budget*: it is clearest around `n * 80` and shrinks as the budget
grows, until at `n * 300` and beyond greedy catches up and the two tie. The claim of this study is
therefore specifically about **simulation efficiency**, not universal dominance: the search finds the
worst pair with fewer simulations, which is exactly what a budgeted audit needs. We chose the budget
on development data; the judgement seeds decide whether the frozen claim holds on unseen systems.

## Results (judgement seeds 6000–6039)

Judged once, on 2026-12-20, over the 40 reserved systems. Every mark was met.

| method | mean damage | mean rollouts |
|---|---|---|
| **attacker** | **0.3297** | **2507** |
| two_best | 0.3228 | 2704 |
| greedy | 0.3259 | 2683 |
| random | 0.2540 | 2704 |

| Comparison | mean (attacker − baseline) | 95% CI | Holm p (Wilcoxon) | verdict |
|---|---|---|---|---|
| vs two_best | +0.0069 | [+0.0023, +0.0122] | 0.054 | **pass** |
| vs greedy | +0.0037 | [+0.0007, +0.0073] | 0.057 | **pass** |
| vs random | +0.0757 | [+0.0582, +0.0949] | 0.000 | **pass** |

The attacker finds a more damaging pair than all three baselines, and does it while simulating
**fewer** rollouts (≈2510 against ≈2700), so it wins on efficiency as the mark intends.

**Read the win honestly.** On most systems the attacker ties the strong baselines: against greedy it
is strictly better on only 28% of systems and the same or worse on the rest, because on a typical
system the worst pair is obvious and every good method finds it. The mean difference is above zero
because of the minority of systems where the two best singles overlap and the coverage prior finds a
better complementary pair. That minority is real and repeatable, which is why the bootstrap interval
clears zero; but the Holm-corrected signed-rank test — which counts wins and ignores their size — sits
just above 0.05, exactly what a small, concentrated effect looks like. The claim is modest and we
keep it modest: a budgeted coverage search beats the baselines on average at a tight budget, mostly by
rescuing the hard minority, not by beating greedy everywhere.

## Why no model here

These systems are generated procedurally: their node ids carry no meaning a reader could use. On
such systems a budgeted search already finds the worst pair near-optimally, and with enough budget
even greedy ties it, so there is nothing for a language model to add — the same conclusion the
[wrong-simulator study](wrong-simulator.md) reached about hidden causes. A model's possible value is
only on systems whose parts *mean* something, where understanding what a part is could suggest an
entry point that structure alone would miss. Testing that fairly needs meaningful systems written by
parties who have not seen our method — the purpose of [the brief](scenario-brief.md) — and is left to
that separate, honest test rather than claimed here.

## Limits

- Damage follows from the graph's parameters; in these simulated systems they are plausible, not
  measured. An attacker on a real system is only as good as its link data.
- Attacks use declared links only. This is not a penetration test and looks for no software flaw.
- The budget is fixed and tight by design. At larger budgets the gap to greedy closes.
- Entry points are treated as equally reachable, which a real adversary would not respect.
