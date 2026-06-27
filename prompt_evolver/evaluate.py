"""Candidate analysis.

Evaluate one candidate (an artifact, e.g. a system prompt) against ALL of an
experiment's tests, with the two-level scoring from docs/RUN_FOLDER.md:

    for each TEST:
        run N samples (sandbox -> subject -> judge)  -> sample scores
        aggregate samples                            -> TEST score (mean+stdev)
    aggregate test scores (weighted)                 -> candidate FITNESS

No optimization loop here — this is the unit the loop will call per candidate.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from prompt_evolver.config import Experiment, Test
from prompt_evolver.judge import judge_run
from prompt_evolver.runner import run_subject, sandbox, snapshot_folder
from prompt_evolver.sampling import aggregate_mean_variance, weighted_mean


@dataclass
class SampleResult:
    index: int
    score: float
    justification: str
    output: str
    transcript: str
    folder_files: list[str]
    num_turns: int
    subject_cost_usd: float
    judge_cost_usd: float
    is_error: bool = False


@dataclass
class TestResult:
    name: str
    weight: float
    aggregate: str
    score: float
    stdev: float
    scores: list[float]
    samples: list[SampleResult] = field(default_factory=list)
    cost_usd: float = 0.0


@dataclass
class CandidateResult:
    fitness: float
    fitness_aggregate: str
    tests: list[TestResult]
    total_cost_usd: float


# Called after each sample completes, for live progress printing.
ProgressFn = Callable[[Test, SampleResult], None]


def _run_one_sample(
    experiment: Experiment,
    test: Test,
    artifact_text: str,
    index: int,
    keep: bool,
) -> SampleResult:
    subject_model = test.subject_model or experiment.subject_model
    judge_model = test.judge_model or experiment.judge_model
    seed_dir = test.folder / test.seed

    with sandbox(experiment.folder, seed_dir, keep=keep) as box:
        run = run_subject(
            task_prompt=test.task_prompt,
            system_prompt=artifact_text,
            model=subject_model,
            cwd=box,
            permission_mode=test.permission_mode,
            timeout_sec=test.timeout_sec,
        )
        # A subject that crashes scores at the bottom of the scale rather than
        # aborting the whole candidate — a prompt that breaks the agent is bad.
        if run.is_error:
            return SampleResult(
                index=index,
                score=float(test.scale[0]),
                justification=f"subject run error: {run.output[:200]}",
                output=run.output,
                transcript=run.transcript,
                folder_files=[],
                num_turns=run.num_turns,
                subject_cost_usd=run.cost_usd,
                judge_cost_usd=0.0,
                is_error=True,
            )

        folder_state = snapshot_folder(box)
        verdict = judge_run(
            task_prompt=test.task_prompt,
            rubric_text=test.rubric_text,
            scale=test.scale,
            model=judge_model,
            transcript=run.transcript,
            folder_state=folder_state,
            output=run.output,
            timeout_sec=test.timeout_sec,
        )

    return SampleResult(
        index=index,
        score=verdict.score,
        justification=verdict.justification,
        output=run.output,
        transcript=run.transcript,
        folder_files=list(folder_state),
        num_turns=run.num_turns,
        subject_cost_usd=run.cost_usd,
        judge_cost_usd=verdict.cost_usd,
    )


def evaluate_candidate(
    experiment: Experiment,
    tests: list[Test],
    artifact_text: str,
    keep: bool = False,
    progress: ProgressFn | None = None,
) -> CandidateResult:
    """Run every test N times, aggregate to test scores, then to fitness."""
    test_results: list[TestResult] = []

    for test in tests:
        samples: list[SampleResult] = []
        for i in range(1, test.sample_count + 1):
            sample = _run_one_sample(experiment, test, artifact_text, i, keep)
            samples.append(sample)
            if progress is not None:
                progress(test, sample)

        agg = aggregate_mean_variance([s.score for s in samples])
        test_results.append(
            TestResult(
                name=test.name,
                weight=test.weight,
                aggregate=test.sample_aggregate,
                score=agg.mean,
                stdev=agg.stdev,
                scores=agg.scores,
                samples=samples,
                cost_usd=sum(s.subject_cost_usd + s.judge_cost_usd for s in samples),
            )
        )

    fitness = weighted_mean(
        [t.score for t in test_results],
        [t.weight for t in test_results],
    )
    return CandidateResult(
        fitness=fitness,
        fitness_aggregate=experiment.fitness_aggregate,
        tests=test_results,
        total_cost_usd=sum(t.cost_usd for t in test_results),
    )
