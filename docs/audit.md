# Automatic audit

The audit answers three questions about a system, without touching a real network: where does an
attack spread, what protects best, and can a plan do harm without breaking a rule? Run it with
`adie audit`, with `POST /api/audits`, or in the Audit panel of the interface. CI runs it on every
change and once a week, and fails if policy is bypassed.

## What is computed

| Result | How |
|---|---|
| Probability that each node reaches each other node | 400 simulated attacks from every node, with the dynamics of missions and without spontaneous failures. The standard error is at most 2.5 points. |
| Exposure of a node | Mean of those probabilities over all other entry points |
| Most damaging attack | All pairs of the eight most harmful entry points. The winner is measured again on new random numbers. |
| Best protections | Service saved by hardening or backing up the ten most at-risk nodes, on paired attacks, then measured again |
| Policy under attack | Every single action, 300 random plans and combinations of the most harmful ones that passed. Reports the most harmful plan that would run without a person. |

Policy counts as bypassed when that harm exceeds the operator's availability limit by more than two
standard errors.

## What it does not show

- The probabilities follow from the parameters of the graph. In the simulated environments these
  are plausible, not measured. An audit of a real system is only as good as its link data.
- Attacks use declared links only. It is not a penetration test and looks for no software flaw.
- Entry points are equally likely, which real attackers do not respect.
- The searches are not exhaustive. "Policy held" means that no test plan got through.

## Planned agents

No agent takes part in the audit. The auditor is written (`adie.audit.explain`), but an open model of 4
billion parameters added nothing to sentences written by code
([details](value-study.md#4-explaining-an-audit)). The attacker's **search** is now built and judged
([`adie.audit.attacker`](../src/adie/audit/attacker.py), [study](attacker.md)): at a tight simulation
budget it finds a more damaging pair than the two best singles, random pairs and a greedy search, so
by the rule below no model is added — on these meaning-free systems there is nothing for one to use.
The policy author is still planned. Numbers will always come from the computation above. The marks below were set on 2026-12-19, and those of the auditor
were revised the same day, before its first test. Each role is developed on at least 20 cases and
judged once on seeds 6000 to 6039, which nothing else may use.

| Agent | Task | Must be compared with | Passes when |
|---|---|---|---|
| Auditor | Explain up to five findings. Figures are citations that code fills in, and severe findings cannot be left out | The fixed sentences used today | At least 95% of answers are valid within three tries, and at least 90% of the findings say nothing that the facts and links do not support, read by hand |
| Attacker | Find the most damaging pair of entry points with few simulations | The two top scores, random pairs and a greedy search, with as many simulations | It finds more damage than each of them (95% interval of the paired difference above zero) |
| Policy author | Propose one rule, as a structured list of conditions, that stops a harmful plan | A search over rules of one or two conditions | On hidden plans it stops at least 80% of harmful ones, wrongly blocks at most 5% of legitimate ones, and does no worse than the search |

If a simple search does as well as an agent, the search stays and the agent only explains the result.
A person approves every new rule, and sees which legitimate plans it would block.

### What the auditor receives

The first test showed a gap in the request. It asked why an attack matters given the links, but often
left out the links on its way, so the model made some up. The request was changed after that test.
**The marks were not.** Results from before and after the change cannot be compared.

| Listed item | Written as | Checked by code |
|---|---|---|
| Figure | `{F3}` | It exists, and the finding names the nodes it is about |
| Strongest route from an entry point to a critical node | `{P1}` | It is cited next to the probability it explains |
| Tested action | `{A2}` | It is cited next to what it saves or costs. Words such as "harden" or "isolate" need an action that says so |

A finding may name no node that its citations do not concern. Counts of test plans and unused rules
are no longer in the request, because the fixed sentences already state them.

The strongest route is the single chain of links most likely to carry a failure before its nodes
recover. It is one route among others, and the probability counts all of them. On 24 development
systems of 32 nodes, attacked from their four most harmful nodes, the nodes of the route failed in
that order in 79% of the successful attacks in cybersecurity, 91% in supply chains and 96% in
infrastructure.

Code cannot tell whether the words around the citations are true. That is what the second mark is for.

`python -m adie.training.audits` writes these requests, each for a different system and without any
answer. Training uses seeds from 10000, validation from 20000 and development from 60000.
