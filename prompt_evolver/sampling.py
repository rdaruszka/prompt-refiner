"""Score aggregation.

Two levels (see docs/RUN_FOLDER.md):
1. sample -> test score   (this test's N sample scores -> one test score)
2. test   -> fitness      (all test scores -> one candidate fitness)

Both levels dispatch by a named mode so new aggregators are additive — the seam
for hybrid/programmatic scoring later. Test-level modes: `mean_variance`,
`pass_rate`. Fitness-level modes: `weighted_mean`, `mean`, `min`.
"""

import statistics
from dataclasses import dataclass


@dataclass
class TestScore:
    """A test's aggregated score. `score` is comparable across modes (0-100-ish:
    a mean of judge scores, or a pass-rate percentage)."""

    score: float
    stdev: float
    scores: list[float]


def aggregate_mean_variance(scores: list[float]) -> TestScore:
    """Mean + standard deviation of the per-sample scores."""
    return TestScore(
        score=statistics.fmean(scores),
        stdev=statistics.stdev(scores) if len(scores) > 1 else 0.0,
        scores=list(scores),
    )


def aggregate_pass_rate(scores: list[float], threshold: float) -> TestScore:
    """Fraction of samples at/above `threshold`, as a 0-100 percentage.

    Expressed as a percentage so a pass-rate test stays comparable with a
    mean-score test when they combine into fitness. The stdev is the spread of
    the pass/fail indicators (also scaled to percentage points).
    """
    indicators = [100.0 if s >= threshold else 0.0 for s in scores]
    return TestScore(
        score=statistics.fmean(indicators),
        stdev=statistics.stdev(indicators) if len(indicators) > 1 else 0.0,
        scores=list(scores),
    )


def aggregate_samples(
    scores: list[float], mode: str, pass_threshold: float | None = None
) -> TestScore:
    """Dispatch sample->test aggregation by the test's configured mode."""
    if mode == "pass_rate":
        if pass_threshold is None:
            raise ValueError("pass_rate aggregation requires a pass_threshold")
        return aggregate_pass_rate(scores, pass_threshold)
    return aggregate_mean_variance(scores)


def weighted_mean(scores: list[float], weights: list[float]) -> float:
    """Combine per-test scores into one fitness by weighted mean."""
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    return sum(s * w for s, w in zip(scores, weights)) / total_weight


def combine_fitness(scores: list[float], weights: list[float], mode: str) -> float:
    """Dispatch test->fitness aggregation by the experiment's configured mode.

    - `weighted_mean` (default): per-test weights matter.
    - `mean`: plain unweighted mean.
    - `min`: worst-case test score (a candidate is only as good as its weakest
      test); useful when every test must hold up.
    """
    if not scores:
        return 0.0
    if mode == "min":
        return min(scores)
    if mode == "mean":
        return statistics.fmean(scores)
    return weighted_mean(scores, weights)
