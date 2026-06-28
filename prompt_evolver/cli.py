"""Command-line entrypoint for the `evolve` command.

Runs the full optimization loop over a run folder: evaluate the seed, then
refine -> evaluate -> select for up to `stop.max_iterations` generations (or
until the target fitness / budget is hit). `--max-iterations 0` just evaluates
the seed and stops.

Override precedence: CLI flag > experiment config > built-in default. Anything
under stop / budget / population / refiner is overridable at launch; test-level
evaluation settings are intrinsic to the test and are not.
"""

import argparse
import sys
from pathlib import Path

from prompt_evolver import dryrun
from prompt_evolver.config import ConfigError, load_run_folder
from prompt_evolver.estimate import estimate_run, render_estimate
from prompt_evolver.loop import run_loop
from prompt_evolver.report import make_reporter
from prompt_evolver.state import load_state


def _apply_overrides(experiment, args) -> None:
    """Layer CLI orchestration overrides onto the loaded experiment in place."""
    overrides = {
        "max_iterations": args.max_iterations,
        "target_fitness": args.target_fitness,
        "max_cost_usd": args.max_cost_usd,
        "max_total_runs": args.max_total_runs,
        "max_total_tokens": args.max_total_tokens,
        "max_parallel_runs": args.max_parallel_runs,
        "population_size": args.population_size,
        "variants_per_round": args.variants_per_round,
        "survivors_per_round": args.survivors_per_round,
    }
    for attr, value in overrides.items():
        if value is not None:
            setattr(experiment, attr, value)


def evolve(
    folder: Path,
    args: argparse.Namespace,
) -> int:
    try:
        experiment, tests = load_run_folder(folder)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    _apply_overrides(experiment, args)

    if args.estimate:
        # Preflight only: price the run, spend nothing, do not execute.
        print(render_estimate(experiment, estimate_run(experiment, tests)))
        return 0

    # max_iterations override already layered onto the experiment above.
    resume = not args.fresh and load_state(folder) is not None

    # Live UI on a real terminal; plain logging when piped / forced.
    reporter = make_reporter(plain=args.plain or not sys.stdout.isatty())

    with reporter.live():
        run_loop(
            experiment,
            tests,
            max_iterations=experiment.max_iterations,
            keep=args.keep_runs,
            save_transcripts=args.save_transcripts,
            resume=resume,
            reporter=reporter,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolve", description="Prompt Evolver")
    parser.add_argument("run_folder", help="path to the experiment run folder")

    # Orchestration overrides (CLI > config > default).
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="override stop.max_iterations (0 = just evaluate the seed)")
    parser.add_argument("--target-fitness", type=float, default=None,
                        help="override stop.target_fitness")
    parser.add_argument("--max-parallel-runs", type=int, default=None,
                        help="override budget.max_parallel_runs (concurrency cap)")
    parser.add_argument("--max-cost-usd", type=float, default=None,
                        help="override budget.max_cost_usd")
    parser.add_argument("--max-total-runs", type=int, default=None,
                        help="override budget.max_total_runs")
    parser.add_argument("--max-total-tokens", type=int, default=None,
                        help="override budget.max_total_tokens")
    parser.add_argument("--population-size", type=int, default=None,
                        help="override population.size")
    parser.add_argument("--variants-per-round", type=int, default=None,
                        help="override refiner.variants_per_round")
    parser.add_argument("--survivors-per-round", type=int, default=None,
                        help="override refiner.survivors_per_round")

    # Modes / output.
    parser.add_argument("--estimate", action="store_true",
                        help="price the run (projected runs + rough cost) and exit; runs nothing")
    parser.add_argument("--dry-run", action="store_true",
                        help="fake every LLM call (sleep + placeholder result); spends no tokens")
    parser.add_argument("--plain", action="store_true",
                        help="plain line logging instead of the live UI")
    parser.add_argument("--keep-runs", action="store_true",
                        help="keep the throwaway sandboxes instead of deleting them")
    parser.add_argument("--save-transcripts", action="store_true",
                        help="also write each sample's full transcript/output to sidecar files")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore any existing results/state.json and start a new run")
    args = parser.parse_args(argv)

    if args.dry_run:
        dryrun.enable()

    return evolve(Path(args.run_folder).expanduser(), args)


if __name__ == "__main__":
    sys.exit(main())
