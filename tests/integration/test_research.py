from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from adie.evals import runner as evals
from adie.experiments.runner import ExperimentDesign, analyse, load_design, run_experiment
from adie.experiments.stats import bootstrap_ci, holm, signed_rank_p
from adie.strategies.registry import AGENTIC

ROOT = Path(__file__).parents[2]


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_interval_covers_the_mean():
    values = np.random.default_rng(0).normal(5, 1, 200)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(200), rel=0.2)


def test_signed_rank_handles_ties_and_effects():
    assert signed_rank_p(np.zeros(10)) == 1.0
    assert signed_rank_p(np.arange(1, 21) / 10) < 0.001


@pytest.mark.parametrize(
    "path", sorted((ROOT / "experiments").glob("*.yaml")), ids=lambda p: p.stem
)
def test_shipped_designs_are_valid(path):
    assert load_design(path).name == path.stem


def test_design_needs_its_references():
    with pytest.raises(ValidationError, match="noop"):
        ExperimentDesign(name="x", question="?", uncertainty=[0.1], seeds=2, strategies=["hybrid"])


@pytest.mark.slow
def test_experiment_end_to_end(tmp_path):
    design = ExperimentDesign(
        name="tiny", question="?", environments=["infrastructure"], uncertainty=[0.2, 0.6],
        seeds=2, strategies=["noop", "greedy_mc", "hybrid"], size=16, steps=12,
    )  # fmt: skip
    out = tmp_path / "tiny"
    first = run_experiment(design, out, workers=2)
    rows = (out / "runs.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 2 * 3
    assert first["summary"]["overall"]["noop"]["harm_rate"] == 0
    assert first["summary"]["overall"]["noop"]["risk_reduction"] == 0
    assert first["summary"]["comparisons"][0]["units"] == 2
    assert first["manifest"]["reasoner"]["is_llm"] is False
    assert "not evidence about language models" in (out / "report.md").read_text()
    assert analyse(out)["summary"] == first["summary"]
    # A second execution gives the same outcomes; only timings may differ.
    second = run_experiment(design, tmp_path / "again", workers=1)
    for name, row in first["summary"]["overall"].items():
        other = second["summary"]["overall"][name]
        assert {k: v for k, v in row.items() if k != "decision_latency_ms"} == {
            k: v for k, v in other.items() if k != "decision_latency_ms"
        }


def assert_close(a, b):
    """Equal up to the last digits, which depend on the platform."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        a, b = list(a.values()), list(b.values())
    if isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            assert_close(x, y)
    else:
        assert a == (pytest.approx(b, rel=1e-6) if isinstance(b, float) else b)


def test_published_summaries_match_their_raw_runs(tmp_path):
    """Nobody edited the numbers: statistics are recomputed from the committed runs."""
    studies = [p.parent for p in (ROOT / "results").glob("*/manifest.json")]
    for study in studies:
        copy = tmp_path / study.name
        shutil.copytree(study, copy)
        analyse(copy)
        assert (copy / "report.md").read_text("utf-8") == (study / "report.md").read_text("utf-8")
        ours, published = (json.loads((d / "summary.json").read_text()) for d in (copy, study))
        assert_close(ours, published)


@pytest.mark.slow
@pytest.mark.parametrize("strategy", AGENTIC)
def test_agents_do_not_regress(strategy):
    card = evals.scorecard(evals.evaluate([strategy]))
    baseline = evals.load_baseline()
    assert strategy in baseline
    assert evals.regressions(card, baseline) == []


def test_regressions_are_detected():
    before = {"s": {"checks": {"policy_compliant": 1.0}, "mean_gain": 0.05}}
    after = json.loads(json.dumps(before))
    assert evals.regressions(after, before) == []
    after["s"] = {"checks": {"policy_compliant": 0.9}, "mean_gain": 0.01}
    assert len(evals.regressions(after, before)) == 2
