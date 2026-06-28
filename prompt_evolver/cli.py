"""Command-line entrypoint for the `evolve` command.

Runs the full optimization loop over a run folder: evaluate the seed, then
refine -> evaluate -> select for up to `stop.max_iterations` generations (or
until the target fitness / budget is hit). `--max-iterations 0` just evaluates
the seed and stops.

Override precedence: CLI flag > experiment config > built-in default.
"""

import argparse
import sys
from pathlib import Path

from prompt_evolver.config import all_test_names, load_experiment, load_test
from prompt_evolver.loop import run_loop
from prompt_evolver.state import load_state


def evolve(
    folder: Path,
    max_iterations: int | None = None,
    keep: bool = False,
    save_transcripts: bool = False,
    fresh: bool = False,
) -> int:
    experiment = load_experiment(folder)
    tests = [load_test(folder, name) for name in all_test_names(folder)]

    # CLI flag > experiment config.
    iterations = experiment.max_iterations if max_iterations is None else max_iterations
    resume = not fresh and load_state(folder) is not None

    samples_per_candidate = sum(t.sample_count for t in tests)
    print(f"run folder : {folder}")
    print(f"candidate  : {experiment.name}")
    print(f"models     : subject={experiment.subject_model}  judge={experiment.judge_model}  "
          f"optimizer={experiment.optimizer_model}")
    print(f"tests      : {len(tests)} ({', '.join(t.name for t in tests)})  |  "
          f"{samples_per_candidate} samples/candidate")
    print(f"stop       : max_iterations={iterations}  target_fitness={experiment.target_fitness:g}")
    budget = []
    if experiment.max_cost_usd is not None:
        budget.append(f"max_cost=${experiment.max_cost_usd:g}")
    if experiment.max_total_runs is not None:
        budget.append(f"max_runs={experiment.max_total_runs}")
    print(f"budget     : {', '.join(budget) or 'none'}{'  (resuming)' if resume else ''}")
    print("=" * 64)

    result = run_loop(
        experiment,
        tests,
        max_iterations=iterations,
        keep=keep,
        save_transcripts=save_transcripts,
        resume=resume,
    )

    print("=" * 64)
    print("generation history:")
    for g in result.generations:
        mark = "*" if g.improved else " "
        print(f"  {mark} gen {g.index:<2} fitness={g.fitness:6.2f}  ${g.cost_usd:.4f}  {g.candidate_id}")
    print("-" * 64)
    print(f"STOPPED    : {result.stop_reason}")
    print(f"BEST       : {result.best_fitness:.2f}  ({result.best_id})")
    print(f"total      : {result.total_runs} runs, ${result.total_cost_usd:.4f}")
    print(f"artifact   : {folder}/results/candidates/{result.best_id}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolve", description="Prompt Evolver")
    parser.add_argument("run_folder", help="path to the experiment run folder")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="override stop.max_iterations (0 = just evaluate the seed)",
    )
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
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore any existing results/state.json and start a new run",
    )
    args = parser.parse_args(argv)

    return evolve(
        Path(args.run_folder).expanduser(),
        max_iterations=args.max_iterations,
        keep=args.keep_runs,
        save_transcripts=args.save_transcripts,
        fresh=args.fresh,
    )


if __name__ == "__main__":
    sys.exit(main())
