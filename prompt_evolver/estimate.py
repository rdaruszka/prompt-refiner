"""Cost / run-count estimator (preflight).

Distinct from `--dry-run` (which fakes execution): `--estimate` does **no work
at all**. It prices the configured experiment up front — projected sample runs,
LLM invocations, and rough cost — so you can see what a full run would cost
before spending a cent. Run counts are exact; cost is a rough product of an
assumed per-invocation price (`budget.est_cost_per_run_usd`).
"""

from dataclasses import dataclass

from prompt_evolver.config import Experiment, Test


@dataclass
class Estimate:
    samples_per_candidate: int
    candidates: int          # seed + all refined variants over every generation
    samples: int             # what budget.max_total_runs counts
    refiner_calls: int
    llm_invocations: int      # subject + judge per sample, plus refiner calls
    est_cost_usd: float
    over_cost: bool
    over_runs: bool


def estimate_run(experiment: Experiment, tests: list[Test]) -> Estimate:
    """Project the worst-case work for a full run from the config alone."""
    spc = sum(t.sample_count for t in tests)
    gens = experiment.max_iterations
    # Seed candidate + variants_per_round candidates per refine generation.
    candidates = 1 + experiment.variants_per_round * gens
    samples = spc * candidates
    # One refiner call per surviving parent each generation. Parents are capped
    # by the population size, so this is the tight upper bound (early generations
    # with a smaller population make fewer calls).
    parents = min(experiment.survivors_per_round, experiment.population_size)
    refiner_calls = parents * gens
    # Each sample is a subject run plus a judge run.
    llm_invocations = samples * 2 + refiner_calls
    est_cost = llm_invocations * experiment.est_cost_per_run_usd

    over_cost = (
        experiment.max_cost_usd is not None and est_cost > experiment.max_cost_usd
    )
    over_runs = (
        experiment.max_total_runs is not None and samples > experiment.max_total_runs
    )
    return Estimate(
        samples_per_candidate=spc,
        candidates=candidates,
        samples=samples,
        refiner_calls=refiner_calls,
        llm_invocations=llm_invocations,
        est_cost_usd=est_cost,
        over_cost=over_cost,
        over_runs=over_runs,
    )


def render_estimate(experiment: Experiment, est: Estimate) -> str:
    """A plain, human-readable preflight summary."""
    lines = [
        f"Estimate for '{experiment.name}' (no runs executed):",
        f"  generations (max):     {experiment.max_iterations}",
        f"  samples per candidate: {est.samples_per_candidate}",
        f"  candidates (total):    {est.candidates}",
        f"  sample runs (total):   {est.samples}",
        f"  refiner calls:         {est.refiner_calls}",
        f"  LLM invocations:       {est.llm_invocations}",
        f"  est. cost:             ~${est.est_cost_usd:.2f} "
        f"(@ ${experiment.est_cost_per_run_usd:.3f}/invocation)",
    ]
    if experiment.max_total_runs is not None:
        flag = "  ⚠ EXCEEDS" if est.over_runs else "  within"
        lines.append(f"  vs max_total_runs={experiment.max_total_runs}:{flag}")
    if experiment.max_cost_usd is not None:
        flag = "  ⚠ EXCEEDS" if est.over_cost else "  within"
        lines.append(f"  vs max_cost_usd=${experiment.max_cost_usd:.2f}:{flag}")
    lines.append(
        "  (cost is rough — set budget.est_cost_per_run_usd to calibrate; "
        "the live loop still enforces the real budget.)"
    )
    return "\n".join(lines)
