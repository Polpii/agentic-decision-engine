"""Requests exactly as the auditor receives them, without any answer.

Run ``python -m adie.training.audits train 1000 var/training/auditor/2/requests-train.jsonl``.
Every request describes a different system. An answer is acceptable when
``adie.audit.citations.answer_schema`` accepts it, which says nothing about the truth of its words.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from adie.agents.prompts import AUDITOR
from adie.audit.citations import answer_schema
from adie.audit.explain import SUBMIT, audit_facts, auditor_task
from adie.audit.report import AuditRequest, run_audit
from adie.core.rng import stream
from adie.environments import ENVIRONMENTS
from adie.policy.engine import Constraints
from adie.runtime.mission import MissionConfig
from adie.training.dataset import RESERVED
from adie.training.dataset import SPLITS as DECISIONS

#: First seed and number of seeds of each split. The final judgement uses seeds 6000 to 6039.
SPLITS = {
    "train": DECISIONS["train"],
    "validation": DECISIONS["validation"],
    "development": (60_000, 1_000),
}


def request(split: str, k: int) -> dict[str, Any]:
    """Request number ``k`` of a split. Sizes, durations and limits vary between systems."""
    first, count = SPLITS[split]
    seed = first + k
    if not 0 <= k < count or seed in RESERVED:
        raise ValueError(f"request {k} does not belong to the {split} split")
    environments = sorted(ENVIRONMENTS)
    environment = environments[k % len(environments)]
    rng = stream(seed, "auditor", environment)
    size, steps = int(rng.integers(16, 49)), int(rng.choice([12, 24, 36]))
    limit = float(rng.choice([0.01, 0.02, 0.05, 0.08]))
    graph = MissionConfig(environment=environment, size=size, seed=seed).scenario().graph
    report = run_audit(
        AuditRequest(
            environment=environment,
            size=size,
            seed=seed,
            steps=steps,
            constraints=Constraints(max_availability_sacrifice=limit),
        )
    )
    facts = audit_facts(report, graph)
    names = [n.name for n in graph.nodes]
    schema = answer_schema(facts, names)
    tool = StructuredTool.from_function(
        func=lambda **_: None,
        name=SUBMIT,
        description=f"Finish the task. {schema.__doc__}",
        args_schema=schema,
    )
    return {
        "id": f"{environment}-{size}-{seed}",
        "split": split,
        "messages": [
            {"role": "system", "content": AUDITOR},
            {"role": "user", "content": json.dumps(auditor_task(report, facts))},
        ],
        "tools": [convert_to_openai_tool(tool)],
        "facts": [f.model_dump() for f in facts],
        "names": names,
        "policy_breached": report.policy.breached,
        "fixed_sentences": [f.model_dump() for f in report.findings],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=sorted(SPLITS))
    parser.add_argument("count", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(args.workers) as pool,
        args.output.open("w", encoding="utf-8", newline="\n") as out,
    ):
        for row in pool.map(partial(request, args.split), range(args.count), chunksize=4):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
