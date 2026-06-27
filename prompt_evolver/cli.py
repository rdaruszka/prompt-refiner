"""Command-line entrypoint for the `evolve` command.

Current slice: run ONE test from a run folder a single time, judge it, and store
the result. Lifecycle: create sandbox → copy seed in → inject the artifact as the
system prompt → run the task once → (sandbox still alive) judge the full
transcript + folder state → persist the record → clean up. No sampling loop,
refinement, or optimization yet.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from prompt_evolver.config import load_experiment, load_test, first_test_name
from prompt_evolver.judge import judge_run
from prompt_evolver.runner import run_subject, sandbox, snapshot_folder
from prompt_evolver.state import new_run_id, store_run_result, store_transcript

_OUTPUT_PREVIEW_CHARS = 280


def run_single_test(
    folder: Path,
    test_name: str | None = None,
    keep: bool = False,
    save_transcript: bool = False,
) -> int:
    exp = load_experiment(folder)
    name = test_name or first_test_name(folder)
    test = load_test(folder, name)

    subject_model = test.subject_model or exp.subject_model
    judge_model = test.judge_model or exp.judge_model
    system_prompt = exp.artifact_text
    seed_dir = test.folder / test.seed

    print(f"run folder : {folder}")
    print(f"test       : {test.name}")
    print(f"subject    : {subject_model}")
    print(f"judge      : {judge_model}")
    print(f"task       : {test.task_prompt}")
    print("=" * 60)

    with sandbox(folder, seed_dir, keep=keep) as box:
        run = run_subject(
            task_prompt=test.task_prompt,
            system_prompt=system_prompt,
            model=subject_model,
            cwd=box,
            permission_mode=test.permission_mode,
            timeout_sec=test.timeout_sec,
        )
        if run.is_error:
            print(f"subject ERROR (exit {run.exit_code}): {run.output}")
            return 1

        # Judge while the sandbox still exists, so it can see folder state.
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

    run_id = new_run_id()
    record = {
        "id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "test": test.name,
        "subject_model": subject_model,
        "judge_model": judge_model,
        "system_prompt": system_prompt,
        "task_prompt": test.task_prompt,
        "score": verdict.score,
        "justification": verdict.justification,
        "output_preview": run.output[:_OUTPUT_PREVIEW_CHARS],
        "folder_files": list(folder_state),
        "num_turns": run.num_turns,
        "subject_cost_usd": run.cost_usd,
        "judge_cost_usd": verdict.cost_usd,
        "total_cost_usd": run.cost_usd + verdict.cost_usd,
    }

    # Heavy data (full output, transcript, folder contents) is opt-in and goes to
    # a sidecar file so the queryable record stays small.
    if save_transcript:
        folder_dump = "\n\n".join(f"### {p}\n{c}" for p, c in folder_state.items())
        sidecar = store_transcript(
            folder,
            run_id,
            f"# Final answer\n{run.output}\n\n"
            f"# Transcript\n{run.transcript}\n\n"
            f"# Final folder state\n{folder_dump or '(none)'}\n",
        )
        record["transcript_file"] = sidecar.name

    result_path = store_run_result(folder, record)

    print("output:")
    print(run.output)
    print("=" * 60)
    print(f"score      : {verdict.score:g}  ({verdict.justification})")
    print(f"folder     : {len(folder_state)} file(s) — {', '.join(folder_state) or 'none'}")
    print(f"cost       : ${record['total_cost_usd']:.4f}  "
          f"(subject ${run.cost_usd:.4f} + judge ${verdict.cost_usd:.4f})")
    print(f"stored     : {result_path}")
    if save_transcript:
        print(f"transcript : {result_path.with_name(record['transcript_file'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolve", description="Prompt Evolver")
    parser.add_argument("run_folder", help="path to the experiment run folder")
    parser.add_argument("--test", help="test name to run (default: first test)")
    parser.add_argument(
        "--keep-runs",
        action="store_true",
        help="keep the throwaway sandbox instead of deleting it",
    )
    parser.add_argument(
        "--save-transcript",
        action="store_true",
        help="also write the full transcript/output/folder dump to a sidecar file",
    )
    args = parser.parse_args(argv)

    return run_single_test(
        Path(args.run_folder).expanduser(),
        args.test,
        keep=args.keep_runs,
        save_transcript=args.save_transcript,
    )


if __name__ == "__main__":
    sys.exit(main())
