"""Score aggregation.

Two levels (see docs/RUN_FOLDER.md):
1. sample -> test score   (this test's N sample scores -> mean + variance)
2. test   -> fitness      (all test scores -> one candidate fitness)
"""

import statistics
from dataclasses import dataclass


@dataclass
class TestScore:
    mean: float
    stdev: float
    scores: list[float]


def aggregate_mean_variance(scores: list[float]) -> TestScore:
    """Aggregate per-sample scores into mean + standard deviation."""
    return TestScore(
        mean=statistics.fmean(scores),
        stdev=statistics.stdev(scores) if len(scores) > 1 else 0.0,
        scores=list(scores),
    )


def weighted_mean(scores: list[float], weights: list[float]) -> float:
    """Combine per-test scores into one fitness by weighted mean."""
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    return sum(s * w for s, w in zip(scores, weights)) / total_weight
