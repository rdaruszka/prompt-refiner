"""Command-line entrypoint for the `evolve` command.

Current slice: full **candidate analysis**. Evaluate one candidate (the seed
artifact) against ALL tests, running each test N times, aggregating samples ->
test scores -> fitness, and storing the candidate once with its results. No
optimization loop / refinement yet.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from prompt_evolver.config import Experiment, all_test_names, load_experiment, load_test
from prompt_evolver.evaluate import CandidateResult, SampleResult, TestResult, evaluate_candidate
from prompt_evolver.state import new_id, store_candidate

_OUTPUT_PREVIEW_CHARS = 280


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


def _build_results(
    candidate_id: str,
    experiment: Experiment,
    artifact_filename: str,
    result: CandidateResult,
    transcripts: dict[str, str] | None,
) -> dict:
    tests = []
    for test in result.tests:
        samples = []
        for s in test.samples:
            ref = None
            if transcripts is not None:
                ref = f"transcripts/{test.name}-{s.index}.txt"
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

    return {
        "candidate_id": candidate_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "artifact_file": artifact_filename,
        "models": {"subject": experiment.subject_model, "judge": experiment.judge_model},
        "fitness": result.fitness,
        "fitness_aggregate": result.fitness_aggregate,
        "total_cost_usd": result.total_cost_usd,
        "tests": tests,
    }


def _collect_transcripts(result: CandidateResult) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for test in result.tests:
        for s in test.samples:
            transcripts[f"{test.name}-{s.index}.txt"] = (
                f"# Final answer\n{s.output}\n\n# Transcript\n{s.transcript}\n"
            )
    return transcripts


def analyze_candidate(folder: Path, keep: bool = False, save_transcripts: bool = False) -> int:
    experiment = load_experiment(folder)
    tests = [load_test(folder, name) for name in all_test_names(folder)]
    artifact_text = experiment.artifact_text
    artifact_filename = f"artifact{experiment.artifact_path.suffix}"

    print(f"run folder : {folder}")
    print(f"candidate  : {experiment.name} ({artifact_filename})")
    print(f"models     : subject={experiment.subject_model}  judge={experiment.judge_model}")
    total_samples = sum(t.sample_count for t in tests)
    print(f"tests      : {len(tests)} ({', '.join(t.name for t in tests)})  |  {total_samples} total samples")
    print("=" * 64)

    def progress(test, sample: SampleResult) -> None:
        flag = " [ERR]" if sample.is_error else ""
        print(f"[{test.name} {sample.index}/{test.sample_count}]{flag} "
              f"score={sample.score:g}  {sample.justification}")

    result = evaluate_candidate(experiment, tests, artifact_text, keep=keep, progress=progress)

    candidate_id = new_id()
    transcripts = _collect_transcripts(result) if save_transcripts else None
    results = _build_results(candidate_id, experiment, artifact_filename, result, transcripts)
    cand_dir = store_candidate(
        folder, candidate_id, artifact_text, artifact_filename, results, transcripts
    )

    print("=" * 64)
    for test in result.tests:
        print(f"test {test.name:<16} score={test.score:6.1f}  stdev={test.stdev:5.1f}  "
              f"weight={test.weight:g}  scores={[f'{s:g}' for s in test.scores]}")
    print("-" * 64)
    print(f"FITNESS    : {result.fitness:.2f}  ({result.fitness_aggregate})")
    print(f"cost       : ${result.total_cost_usd:.4f}")
    print(f"stored     : {cand_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolve", description="Prompt Evolver")
    parser.add_argument("run_folder", help="path to the experiment run folder")
    parser.add_argument(
        "--keep-runs",
        action="store_true",
        help="keep the throwaway sandboxes instead of deleting them",
    )
    parser.add_argument(
        "--save-transcripts",
        action="store_true",
        help="also write each sample's full transcript/output to sidecar files",
    )
    args = parser.parse_args(argv)

    return analyze_candidate(
        Path(args.run_folder).expanduser(),
        keep=args.keep_runs,
        save_transcripts=args.save_transcripts,
    )


if __name__ == "__main__":
    sys.exit(main())
