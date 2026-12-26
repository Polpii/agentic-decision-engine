# An exact account of the harm of planning

*Not registered in advance.* Written 2026-12-25, after the third round of reviews of the paper. The
design was fixed and its analyses written in [`research/decomposition.py`](../research/decomposition.py)
before the evaluation seeds ran. It was checked on development seeds 92300 to 92319, which are reported
below.

## Why

All three reviewers made the same point: the audit of [`direction.md`](direction.md) is not the error
term of the bound. At each decision it swaps the true hidden mechanism into the planner's simulator, but
it keeps:

- the planner's belief about which components have failed;
- its noisy map and parameters;
- its objective, mean plus tail;

and it is compared with one realised mission. Several of its "the condition held" results follow from
how it is built.

## The identity

The performance-difference lemma (Kakade and Langford, 2002) gives an exact closed-loop account. Write
γ_k for the true gain of the plan executed at decision k: the rest of the mission doing nothing, minus
the rest of the mission with the plan then nothing, as an expected loss. Then

    loss(planning) − loss(nothing) = − Σ_k E[γ_k] = Σ_k E[ω_k] − Σ_k E[β_k]

where β_k is the gain the planner believes in and ω_k = β_k − γ_k is its optimism. The proof
telescopes over the policies that plan until decision k and then do nothing. The mission loss is a sum
over steps plus a cost linear in spending, which the lemma needs. The paper states it as
Proposition 2.

## Design

- **What is valued.** At every decision where the planner acts, the chosen plan and doing nothing are
  valued with the mean loss, using 192 rollouts on common random numbers.
- **The four simulators.** They differ one part at a time:
  1. `planner`: the planner's own simulator, with its estimated map, its belief and its mechanism;
  2. `cause`: the same, with the true mechanism. This is the audit of the earlier studies;
  3. `map`: also the true map and parameters, with no parameter noise;
  4. `world`: also the true failed components. This is a twin of the true world. It resets service and
     buffers to their values for those failures, so it is close to exact, not exact.
- **Systems.** The three generated environments and the five grid topologies with at least 15 buses
  (`storm` needs 15 components, so IEEE 14 is left out).
- **Worlds.** 20 per system, seeds 95000 to 95019.
- **Conditions.** No error, and each mechanism missing and phantom at full strength.
- **Planner.** Greedy Monte Carlo at uncertainty 0.4. Systems are the unit of inference.

## Results (evaluation, seeds 95000–95019)

`python research/decomposition.py report evaluation`. Values are means ± 95% half-widths over
8 systems.

| Error | Harm observed | Twin harm | Residual | Believed gain | Optimism | Mechanism part | Map part | State part |
|---|---|---|---|---|---|---|---|---|
| none | −0.079 ± 0.054 | −0.088 | +0.009 ± 0.014 | 0.076 | −0.012 ± 0.011 | 0 | −0.003 | −0.009 |
| missing storm | −0.005 ± 0.013 | −0.013 | +0.008 ± 0.006 | 0.070 | +0.057 ± 0.033 | +0.056 | +0.002 | −0.002 |
| phantom storm | −0.055 ± 0.050 | −0.057 | +0.002 ± 0.019 | 0.022 | −0.035 ± 0.035 | −0.024 | −0.001 | −0.009 |
| missing remote | −0.035 ± 0.043 | −0.050 | +0.014 ± 0.016 | 0.068 | +0.018 ± 0.022 | +0.010 | +0.005 | +0.003 |
| phantom remote | −0.046 ± 0.054 | −0.052 | +0.006 ± 0.018 | 0.110 | +0.058 ± 0.050 | +0.076 | −0.008 | −0.010 |
| missing rebound | +0.095 ± 0.051 | +0.098 | −0.003 ± 0.009 | 0.066 | +0.164 ± 0.078 | +0.192 | −0.005 | −0.024 |
| phantom rebound | −0.037 ± 0.034 | −0.049 | +0.012 ± 0.013 | 0.045 | −0.004 ± 0.008 | 0 | +0.002 | −0.006 |

- **The account closes.** Pooled over the conditions, the residual is +0.007 ± 0.009 with systems as
  the unit. Observed harm and twin harm correlate at 0.76 over 1,120 worlds. The residual is slightly
  positive, as expected from the twin's reset of service.
- **Optimism must exceed the believed gain.** A missing rebound is the only condition where the optimism
  is larger than the believed gain, and the only one where planning lost. A phantom remote is
  optimistic, but less so than the gain the planner believes in.
- **Without a hidden mechanism**, the planner is slightly pessimistic, mostly about the state.
- **Single worlds.** The optimism exceeded the believed gain in 52% of the worlds where planning lost,
  and in 9% of the others.

The first evaluation ran at commit 891de6e. Its provenance check was broken (see
[`research-protocol.md`](research-protocol.md)). The evaluation was therefore run again at commit
be4a1ce, after the check was fixed, and gave the same file byte for byte.

## Development (seeds 92310–92319)

On 10 worlds per system, the residuals ranged from −0.016 to +0.007, and no p-value was below 0.26. The
pattern of the optimism was the same as above.
