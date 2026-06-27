"""Sample aggregation: combine N per-sample scores into one test score."""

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
