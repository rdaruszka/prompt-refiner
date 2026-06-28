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
from datetime import datetime, timezone

from prompt_evolver.config import Experiment, Test
from prompt_evolver.judge import judge_run
from prompt_evolver.runner import run_subject, sandbox, snapshot_changes
from prompt_evolver.sampling import aggregate_mean_variance, weighted_mean

_OUTPUT_PREVIEW_CHARS = 280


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
    rate_limited: bool = False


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
        # Inject the candidate artifact per its type: a CLAUDE.md is written into
        # the sandbox so Claude Code loads it natively (keeping the real agent
        # system prompt); everything else is passed as the system prompt.
        ignore: frozenset[str] = frozenset()
        if experiment.target_type == "claude_md":
            (box / "CLAUDE.md").write_text(artifact_text)
            ignore = frozenset({"CLAUDE.md"})
            system_prompt = None
        else:
            system_prompt = artifact_text

        run = run_subject(
            task_prompt=test.task_prompt,
            system_prompt=system_prompt,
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
                rate_limited=run.rate_limited,
            )

        folder_state = snapshot_changes(box, seed_dir, ignore=ignore)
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
        rate_limited=run.rate_limited,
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


def collect_transcripts(result: CandidateResult) -> dict[str, str]:
    """Map `<test>-<sample>.txt` -> full transcript/output, for opt-in sidecars."""
    transcripts: dict[str, str] = {}
    for test in result.tests:
        for s in test.samples:
            transcripts[f"{test.name}-{s.index}.txt"] = (
                f"# Final answer\n{s.output}\n\n# Transcript\n{s.transcript}\n"
            )
    return transcripts


def _sample_record(sample: SampleResult, transcript_ref: str | None) -> dict:
    rec = {
        "index": sample.index,
        "score": sample.score,
        "justification": sample.justification,
        "output_preview": sample.output[:_OUTPUT_PREVIEW_CHARS],
        "folder_files": sample.folder_files,
        "num_turns": sample.num_turns,
        "subject_cost_usd": sample.subject_cost_usd,
        "judge_cost_usd": sample.judge_cost_usd,
        "is_error": sample.is_error,
    }
    if transcript_ref is not None:
        rec["transcript_file"] = transcript_ref
    return rec


def candidate_record(
    experiment: Experiment,
    candidate_id: str,
    artifact_filename: str,
    result: CandidateResult,
    with_transcripts: bool = False,
    extra: dict | None = None,
) -> dict:
    """Build the lean, JSON-serializable results record for one candidate."""
    tests = []
    for test in result.tests:
        samples = []
        for s in test.samples:
            ref = f"transcripts/{test.name}-{s.index}.txt" if with_transcripts else None
            samples.append(_sample_record(s, ref))
        tests.append({
            "name": test.name,
            "weight": test.weight,
            "aggregate": test.aggregate,
            "score": test.score,
            "stdev": test.stdev,
            "scores": test.scores,
            "cost_usd": test.cost_usd,
            "samples": samples,
        })

    record = {
        "candidate_id": candidate_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "artifact_file": artifact_filename,
        "models": {"subject": experiment.subject_model, "judge": experiment.judge_model},
        "fitness": result.fitness,
        "fitness_aggregate": result.fitness_aggregate,
        "total_cost_usd": result.total_cost_usd,
        "tests": tests,
    }
    if extra:
        record.update(extra)
    return record
