"""The optimization loop.

Closes the cycle: evaluate the seed, then each generation refine the current
champion into N variants, evaluate them, and greedily keep the best. Repeat
until a stop condition fires.

Stop conditions (whichever comes first):
- `stop.max_iterations` — a HARD cap on refine generations. Always set (defaults
  if absent) so the loop can never run unbounded. This is the "don't loop more
  than X times" knob; the CLI can override it.
- `stop.target_fitness` — stop early once the champion reaches it.
- `budget.max_cost_usd` / `budget.max_total_runs` — stop if the next candidate
  would exceed the spend or run budget.

Selection is greedy single-champion hill-climbing for now (population /
multi-survivor selection is a later step). Progress is checkpointed to
`results/state.json` after every generation so a later run can resume.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

from prompt_evolver.config import Experiment, Test
from prompt_evolver.evaluate import (
    CandidateResult,
    candidate_record,
    collect_transcripts,
    evaluate_candidate,
)
from prompt_evolver.refiner import refine
from prompt_evolver.report import Reporter
from prompt_evolver.state import load_state, new_id, store_candidate, store_state


@dataclass
class Generation:
    index: int
    candidate_id: str | None
    fitness: float
    improved: bool
    cost_usd: float


@dataclass
class LoopResult:
    best_id: str
    best_fitness: float
    best_artifact: str
    generations: list[Generation]
    total_cost_usd: float
    total_runs: int
    stop_reason: str


def _over_budget(
    experiment: Experiment,
    total_cost: float,
    total_runs: int,
    samples_per_candidate: int,
) -> bool:
    """True if launching one more candidate would exceed a budget cap."""
    if experiment.max_cost_usd is not None and total_cost >= experiment.max_cost_usd:
        return True
    if (experiment.max_total_runs is not None
            and total_runs + samples_per_candidate > experiment.max_total_runs):
        return True
    return False


def _feedback_text(result: CandidateResult) -> str:
    """Render a candidate's scores + judge critiques as refiner feedback."""
    lines = [f"Current fitness: {result.fitness:.1f} ({result.fitness_aggregate})", ""]
    for test in result.tests:
        lines.append(
            f"Test '{test.name}' (weight {test.weight:g}): "
            f"mean score {test.score:.1f}, stdev {test.stdev:.1f}"
        )
        for s in test.samples:
            lines.append(f"  - sample {s.index} scored {s.score:g}: {s.justification}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _evaluate_and_store(
    experiment: Experiment,
    tests: list[Test],
    artifact_text: str,
    candidate_id: str,
    keep: bool,
    save_transcripts: bool,
    extra: dict,
    reporter: Reporter,
) -> CandidateResult:
    artifact_filename = f"artifact{experiment.artifact_path.suffix}"
    sample_total = sum(t.sample_count for t in tests)
    reporter.on_candidate_start(candidate_id=candidate_id, sample_total=sample_total)

    def progress(test, sample) -> None:
        reporter.on_sample_done(
            candidate_id=candidate_id, test_name=test.name,
            sample_index=sample.index, sample_count=test.sample_count,
            score=sample.score, is_error=sample.is_error, rate_limited=sample.rate_limited,
        )

    result = evaluate_candidate(experiment, tests, artifact_text, keep=keep, progress=progress)
    transcripts = collect_transcripts(result) if save_transcripts else None
    record = candidate_record(
        experiment, candidate_id, artifact_filename, result,
        with_transcripts=save_transcripts, extra=extra,
    )
    store_candidate(experiment.folder, candidate_id, artifact_text, artifact_filename, record, transcripts)
    reporter.on_candidate_done(
        candidate_id=candidate_id, fitness=result.fitness, cost_usd=result.total_cost_usd)
    return result


def _state_dict(
    experiment: Experiment,
    best_id: str,
    best_fitness: float,
    best_feedback: str,
    generations_done: int,
    total_cost: float,
    total_runs: int,
    stop_reason: str,
    history: list[Generation],
) -> dict:
    return {
        "experiment": experiment.name,
        "best_id": best_id,
        "best_fitness": best_fitness,
        "best_feedback": best_feedback,
        "generations_done": generations_done,
        "max_iterations": experiment.max_iterations,
        "target_fitness": experiment.target_fitness,
        "total_cost_usd": total_cost,
        "total_runs": total_runs,
        "stop_reason": stop_reason,
        "history": [vars(g) for g in history],
    }


def run_loop(
    experiment: Experiment,
    tests: list[Test],
    max_iterations: int,
    keep: bool = False,
    save_transcripts: bool = False,
    resume: bool = False,
    reporter: Reporter | None = None,
) -> LoopResult:
    reporter = reporter or Reporter()
    folder = experiment.folder
    artifact_filename = f"artifact{experiment.artifact_path.suffix}"
    samples_per_candidate = sum(t.sample_count for t in tests)

    reporter.on_start(
        experiment=experiment, test_names=[t.name for t in tests],
        samples_per_candidate=samples_per_candidate, iterations=max_iterations, resume=resume,
    )

    history: list[Generation] = []
    total_cost = 0.0
    total_runs = 0

    prior = load_state(folder) if resume else None
    if prior:
        best_id = prior["best_id"]
        champion_text = (folder / "results" / "candidates" / best_id / artifact_filename).read_text()
        best_fitness = prior["best_fitness"]
        best_feedback = prior.get("best_feedback", "")
        total_cost = prior.get("total_cost_usd", 0.0)
        total_runs = prior.get("total_runs", 0)
        history = [Generation(**g) for g in prior.get("history", [])]
        generations_done = prior.get("generations_done", 0)
        reporter.on_resume(
            best_id=best_id, best_fitness=best_fitness,
            generations_done=generations_done, total_cost=total_cost)
    else:
        # Generation 0: the seed candidate.
        champion_text = experiment.artifact_text
        best_id = f"gen00-{new_id()}"
        reporter.on_generation_start(gen=0, n_candidates=1)
        result = _evaluate_and_store(
            experiment, tests, champion_text, best_id, keep, save_transcripts,
            extra={"generation": 0, "parent_id": None}, reporter=reporter,
        )
        total_cost += result.total_cost_usd
        total_runs += samples_per_candidate
        best_fitness = result.fitness
        best_feedback = _feedback_text(result)
        generations_done = 0
        history.append(Generation(0, best_id, best_fitness, True, result.total_cost_usd))
        reporter.on_generation_done(gen=0, best_fitness=best_fitness, improved=True)
        store_state(folder, _state_dict(
            experiment, best_id, best_fitness, best_feedback, 0,
            total_cost, total_runs, "in_progress", history))

    stop_reason = "max_iterations"
    for gen in range(generations_done + 1, max_iterations + 1):
        # Pre-generation stop checks.
        if best_fitness >= experiment.target_fitness:
            stop_reason = "target_fitness_reached"
            break
        if experiment.max_cost_usd is not None and total_cost >= experiment.max_cost_usd:
            stop_reason = "cost_budget_reached"
            break
        if (experiment.max_total_runs is not None
                and total_runs + samples_per_candidate > experiment.max_total_runs):
            stop_reason = "run_budget_reached"
            break

        reporter.on_refine(gen=gen, n_variants=experiment.variants_per_round)
        try:
            ref = refine(
                goal=experiment.goal_text,
                artifact_text=champion_text,
                feedback=best_feedback,
                n=experiment.variants_per_round,
                model=experiment.optimizer_model,
                run_folder=experiment.folder,
                suffix=experiment.artifact_path.suffix,
                timeout_sec=experiment.refiner_timeout_sec,
            )
        except (RuntimeError, ValueError) as exc:
            # Refiner timed out or returned nothing usable: stop cleanly with the
            # best-so-far intact rather than crashing and losing the generation.
            stop_reason = "refiner_failed"
            reporter.on_message(f"refiner failed ({exc}); stopping with best so far")
            break
        total_cost += ref.cost_usd
        reporter.on_generation_start(gen=gen, n_candidates=len(ref.variants))

        # Evaluate this generation's variants concurrently, up to
        # max_parallel_runs at once. Each candidate evaluates fully (all samples,
        # judged, stored) before it counts — so the budget stops the loop at that
        # natural boundary. We collect results in this thread as futures finish,
        # so cost/run accounting stays single-threaded and lock-free.
        cap = max(1, experiment.max_parallel_runs)
        parent_id = best_id
        gen_best: tuple[str, str, CandidateResult] | None = None
        gen_cost = ref.cost_usd
        budget_stop = False
        pending_variants = iter(enumerate(ref.variants, start=1))

        with ThreadPoolExecutor(max_workers=cap) as pool:
            inflight: dict = {}

            def submit_next() -> bool:
                for vi, vtext in pending_variants:
                    cid = f"gen{gen:02d}-v{vi}-{new_id()}"
                    fut = pool.submit(
                        _evaluate_and_store, experiment, tests, vtext, cid, keep,
                        save_transcripts,
                        {"generation": gen, "parent_id": parent_id, "variant_index": vi},
                        reporter,
                    )
                    inflight[fut] = (cid, vtext)
                    return True
                return False

            for _ in range(cap):
                if not submit_next():
                    break

            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in done:
                    cid, vtext = inflight.pop(fut)
                    vresult = fut.result()
                    total_cost += vresult.total_cost_usd
                    gen_cost += vresult.total_cost_usd
                    total_runs += samples_per_candidate
                    if gen_best is None or vresult.fitness > gen_best[2].fitness:
                        gen_best = (cid, vtext, vresult)

                if not budget_stop and _over_budget(
                        experiment, total_cost, total_runs, samples_per_candidate):
                    budget_stop = True
                    reporter.on_message("budget reached — finishing in-flight variants, "
                                        "launching no more this generation")
                if not budget_stop:
                    while len(inflight) < cap and submit_next():
                        pass

        gen_best_fitness = gen_best[2].fitness if gen_best else best_fitness
        improved = gen_best is not None and gen_best_fitness > best_fitness
        if improved:
            best_id, champion_text, best_result = gen_best
            best_fitness = gen_best_fitness
            best_feedback = _feedback_text(best_result)

        generations_done = gen
        history.append(Generation(
            gen, gen_best[0] if gen_best else None, gen_best_fitness, improved, gen_cost))
        reporter.on_generation_done(gen=gen, best_fitness=best_fitness, improved=improved)
        store_state(folder, _state_dict(
            experiment, best_id, best_fitness, best_feedback, generations_done,
            total_cost, total_runs, "in_progress", history))

        if best_fitness >= experiment.target_fitness:
            stop_reason = "target_fitness_reached"
            break

    store_state(folder, _state_dict(
        experiment, best_id, best_fitness, best_feedback, generations_done,
        total_cost, total_runs, stop_reason, history))

    result = LoopResult(
        best_id=best_id,
        best_fitness=best_fitness,
        best_artifact=champion_text,
        generations=history,
        total_cost_usd=total_cost,
        total_runs=total_runs,
        stop_reason=stop_reason,
    )
    reporter.on_finish(result=result)
    return result
