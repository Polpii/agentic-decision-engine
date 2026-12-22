# Open models as decision makers

**Question.** In the [main study](research-protocol.md) the agents reasoned with an offline,
rule-based stand-in. Does its result hold when a real language model reasons instead? Does a real
model do better than the rules in each agentic role?

This study uses open-weight models served on our own graphics cards. It costs no API fees. It is
written now and will run when the cards are free. Nothing will be run before then, not even a
development request.

## Plan, written before any run (2026-12-23)

### Models

Three open-weight instruction models that can call tools: a small one (about 8 billion
parameters), a medium one (about 30 billion) and the largest that the cards can serve with a context
of 16,384 tokens. Their exact names and revisions will be fixed in a dated addendum to this file,
committed before the first development request. They are served by vLLM through its OpenAI-compatible
interface (`openai:<model>` with `ADIE_OPENAI_URL`), with temperature 0.

The prompts, the tools, the policy gate and the strategies are those of the main study, unchanged.
On development seeds only server settings may be adjusted (tool-call parser, context length,
time-outs), never a prompt.

### Design

| | |
|---|---|
| Environments | `cybersecurity`, `supply_chain`, `infrastructure` (32 nodes) |
| Sensor uncertainty | 0.4 |
| Worlds | 3 environments × 30 seeds = 90, paired across every arm |
| Classical arms | `noop`, `greedy_mc` |
| Agentic arms | `llm_only`, `single_agent`, `multi_agent`, `hybrid`, each with the rule-based stand-in and with each of the three models |

One design file per reasoner, built from
[`experiments/open-models-surrogate.yaml`](../experiments/open-models-surrogate.yaml), saved as
`open-models-<label>.yaml` with the same `name`, changing only that name and the
`reasoner`. [`research/open_models.py`](../research/open_models.py) gathers the folders and applies
the marks below.

### Marks

Differences are paired by world, with t intervals at 95% over the 90 worlds.

1. **Does a real model change the main result?** For each model, `hybrid` minus `greedy_mc`, with
   Holm correction over the three models. A model-driven hybrid *beats* search only if the mean is
   below zero with a Holm-corrected p below 0.05. It *matches* search if its 95% interval lies inside
   ±0.010. Otherwise it is reported as worse (interval above zero) or undecided.
2. **Is a real model better than the rules?** For each model and each of the four agentic roles,
   the model minus the stand-in, with Holm correction over the twelve comparisons.
3. **Are the answers valid?** For each model and role, the number of agent turns that gave no valid
   answer and were replaced by the safe default (`agent_fallbacks`), per decision. A role above 0.10
   per decision is reported as failing the format, and its comparisons are marked as measuring the
   default as much as the model.

Cost is reported as tokens and time per decision, not in money, since the cards are ours.

### Seeds

Development on 75000 to 75999. Judgement once on 85000 to 85029.

### What would change the paper

If mark 1 finds a model-driven hybrid that beats search, the paper's main claim is wrong for that
model and must say so. If every model matches or loses, the claim that orchestration adds little
over search is extended from rules to real models.
