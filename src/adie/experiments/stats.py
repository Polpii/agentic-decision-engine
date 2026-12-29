"""Paired statistics for strategy comparisons."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import wilcoxon

from adie.core.rng import stream


def bootstrap_ci(
    values: np.ndarray, *, resamples: int = 10_000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean. ``values`` must be independent units."""
    values = np.asarray(values, float)
    if len(values) < 2:
        return float("nan"), float("nan")
    picks = stream(0, "bootstrap").integers(0, len(values), (resamples, len(values)))
    means = values[picks].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def signed_rank_p(differences: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value. Identical pairs give 1."""
    differences = np.asarray(differences, float)
    if len(differences) < 2 or np.allclose(differences, 0):
        return 1.0
    return float(wilcoxon(differences, zero_method="pratt").pvalue)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    order = np.argsort(p_values).tolist()
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return [float(x) for x in adjusted]
