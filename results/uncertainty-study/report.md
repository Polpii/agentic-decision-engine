# uncertainty-study

**Question.** Do hybrid agentic systems make more reliable decisions under uncertainty than classical or reasoner-only approaches?

**Reasoner.** Offline surrogate (rules, not an LLM). Agentic rows measure orchestration around fixed rules. They are not evidence about language models.

3600 missions: 3 environments, uncertainty [0.1, 0.4, 0.7], 40 seeds, 10 strategies. Lower loss is better. Harm rate is the share of missions that ended worse than with no intervention on the same world.

## Overall

| Strategy | Loss | 95% CI | CVaR90 | Harm rate | Risk reduction | Availability | Violations / mission | Latency (ms) | Rollouts |
|---|--:|:-:|--:|--:|--:|--:|--:|--:|--:|
| No intervention | 0.3076 | 0.2915 to 0.3241 | 0.4489 | 0.0% | 0.0% | 69.4% | 0.00 | 0 | 0 |
| Runbook rules | 0.3334 | 0.3188 to 0.3478 | 0.4950 | 69.7% | 41.3% | 80.0% | 0.00 | 12 | 0 |
| Greedy Monte Carlo | 0.2694 | 0.2549 to 0.2841 | 0.4314 | 37.5% | 32.0% | 78.2% | 0.00 | 439 | 63,655 |
| Integer programming | 0.2732 | 0.2594 to 0.2870 | 0.4277 | 41.7% | 33.8% | 78.6% | 0.00 | 320 | 46,181 |
| Cross-entropy search | 0.2699 | 0.2552 to 0.2849 | 0.4337 | 37.2% | 30.2% | 77.8% | 0.00 | 659 | 84,227 |
| Reasoner alone | 0.3355 | 0.3201 to 0.3505 | 0.4973 | 69.2% | 38.3% | 78.6% | 0.38 | 7 | 0 |
| Single agent | 0.2752 | 0.2602 to 0.2902 | 0.4336 | 37.8% | 23.5% | 76.1% | 0.00 | 112 | 11,173 |
| Multi-agent team | 0.2784 | 0.2636 to 0.2935 | 0.4366 | 48.6% | 24.6% | 76.3% | 0.00 | 168 | 15,156 |
| Hybrid | 0.2686 | 0.2543 to 0.2831 | 0.4298 | 35.8% | 31.4% | 78.1% | 0.00 | 908 | 110,060 |
| Clairvoyant reference | 0.2443 | 0.2300 to 0.2594 | 0.4126 | 22.5% | 46.1% | 82.6% | 0.00 | 447 | 65,814 |

## Hybrid against each strategy

Paired difference in loss. Negative favours Hybrid. Intervals are bootstrapped over (environment, seed) units, p-values are Wilcoxon signed-rank with Holm correction.

| Against | Difference | 95% CI | Better / tied / worse | p (Holm) |
|---|--:|:-:|:-:|--:|
| No intervention | -0.0390 | -0.0507 to -0.0282 | 66% / 0% / 34% | < 0.0001 |
| Runbook rules | -0.0649 | -0.0722 to -0.0577 | 94% / 0% / 6% | < 0.0001 |
| Greedy Monte Carlo | -0.0008 | -0.0030 to +0.0014 | 47% / 16% / 38% | 0.3951 |
| Integer programming | -0.0046 | -0.0111 to +0.0024 | 65% / 0% / 35% | 0.0224 |
| Cross-entropy search | -0.0013 | -0.0041 to +0.0013 | 47% / 7% / 47% | 0.6298 |
| Reasoner alone | -0.0669 | -0.0751 to -0.0589 | 96% / 0% / 4% | < 0.0001 |
| Single agent | -0.0066 | -0.0119 to -0.0014 | 56% / 0% / 44% | 0.0649 |
| Multi-agent team | -0.0099 | -0.0154 to -0.0044 | 66% / 0% / 34% | < 0.0001 |
| Clairvoyant reference | +0.0243 | +0.0157 to +0.0332 | 29% / 0% / 71% | < 0.0001 |

## Mean loss by environment

| Strategy | cybersecurity | supply_chain | infrastructure |
|---|--:|--:|--:|
| No intervention | 0.3578 | 0.2985 | 0.2666 |
| Runbook rules | 0.3529 | 0.3425 | 0.3049 |
| Greedy Monte Carlo | 0.2779 | 0.2792 | 0.2511 |
| Integer programming | 0.2844 | 0.2799 | 0.2551 |
| Cross-entropy search | 0.2789 | 0.2813 | 0.2495 |
| Reasoner alone | 0.3578 | 0.3481 | 0.3004 |
| Single agent | 0.2923 | 0.2820 | 0.2512 |
| Multi-agent team | 0.2908 | 0.2878 | 0.2567 |
| Hybrid | 0.2752 | 0.2785 | 0.2520 |
| Clairvoyant reference | 0.2417 | 0.2533 | 0.2379 |

## Mean loss by uncertainty

| Strategy | 0.1 | 0.4 | 0.7 |
|---|--:|--:|--:|
| No intervention | 0.3076 | 0.3076 | 0.3076 |
| Runbook rules | 0.3060 | 0.3327 | 0.3615 |
| Greedy Monte Carlo | 0.2510 | 0.2741 | 0.2830 |
| Integer programming | 0.2573 | 0.2767 | 0.2855 |
| Cross-entropy search | 0.2515 | 0.2756 | 0.2826 |
| Reasoner alone | 0.3096 | 0.3357 | 0.3611 |
| Single agent | 0.2544 | 0.2811 | 0.2899 |
| Multi-agent team | 0.2552 | 0.2819 | 0.2983 |
| Hybrid | 0.2508 | 0.2751 | 0.2799 |
| Clairvoyant reference | 0.2443 | 0.2443 | 0.2443 |

## Provenance

- Finished 2026-12-18T22:15:34+00:00 in 649.6 s with 8 workers on Windows-10.0.26300. Latencies were measured under that load.
- Code SHA-256 `fbf292633689ea10`, data SHA-256 `bc2d929fbaf29f24`.
- Versions: numpy 2.5.5, scipy 1.18.1, langchain-core 1.9.5, langgraph 1.3.5, python 3.13.1.
