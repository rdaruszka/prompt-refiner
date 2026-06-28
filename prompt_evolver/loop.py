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

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from prompt_evolver.config import Experiment, Test
from prompt_evolver.evaluate import (
    CandidateResult,
    candidate_record,
    collect_transcripts,
    evaluate_candidate,
)
from prompt_evolver.refiner import refine
from prompt_evolver.state import load_state, new_id, store_candidate, store_state

LogFn = Callable[[str], None]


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
    log: LogFn,
) -> CandidateResult:
    artifact_filename = f"artifact{experiment.artifact_path.suffix}"

    def progress(test, sample) -> None:
        tags = ""
        if sample.is_error:
            tags += " [ERR]"
        if sample.rate_limited:
            tags += " [RATE-LIMIT]"
        # Candidate id prefixes each line so parallel candidates stay readable.
        log(f"   [{candidate_id}] {test.name} {sample.index}/{test.sample_count}{tags}  "
            f"score={sample.score:g}  {sample.justification}")
        if sample.rate_limited:
            log(f"   !! RATE LIMIT hit during {candidate_id} "
                f"({test.name} sample {sample.index}) — continuing")

    result = evaluate_candidate(experiment, tests, artifact_text, keep=keep, progress=progress)
    transcripts = collect_transcripts(result) if save_transcripts else None
    record = candidate_record(
        experiment, candidate_id, artifact_filename, result,
        with_transcripts=save_transcripts, extra=extra,
    )
    store_candidate(experiment.folder, candidate_id, artifact_text, artifact_filename, record, transcripts)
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
    log: LogFn = print,
) -> LoopResult:
    folder = experiment.folder
    artifact_filename = f"artifact{experiment.artifact_path.suffix}"
    samples_per_candidate = sum(t.sample_count for t in tests)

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
        log(f"resuming from {best_id}: fitness {best_fitness:.2f}, "
            f"{generations_done} generation(s) done, ${total_cost:.4f} spent")
    else:
        # Generation 0: the seed candidate.
        champion_text = experiment.artifact_text
        best_id = f"gen00-{new_id()}"
        log(f"gen 0 (seed): evaluating {best_id}")
        result = _evaluate_and_store(
            experiment, tests, champion_text, best_id, keep, save_transcripts,
            extra={"generation": 0, "parent_id": None}, log=log,
        )
        total_cost += result.total_cost_usd
        total_runs += samples_per_candidate
        best_fitness = result.fitness
        best_feedback = _feedback_text(result)
        generations_done = 0
        history.append(Generation(0, best_id, best_fitness, True, result.total_cost_usd))
        log(f"gen 0: fitness {best_fitness:.2f}")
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

        log(f"gen {gen}: refining champion -> {experiment.variants_per_round} variants")
        ref = refine(
            goal=experiment.goal_text,
            artifact_text=champion_text,
            feedback=best_feedback,
            n=experiment.variants_per_round,
            model=experiment.optimizer_model,
        )
        total_cost += ref.cost_usd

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
        log(f"   evaluating {len(ref.variants)} variant(s), up to {cap} at once")

        with ThreadPoolExecutor(max_workers=cap) as pool:
            inflight: dict = {}

            def submit_next() -> bool:
                for vi, vtext in pending_variants:
                    cid = f"gen{gen:02d}-v{vi}-{new_id()}"
                    fut = pool.submit(
                        _evaluate_and_store, experiment, tests, vtext, cid, keep,
                        save_transcripts,
                        {"generation": gen, "parent_id": parent_id, "variant_index": vi},
                        log,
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
                    log(f"   [{cid}] complete: fitness {vresult.fitness:.2f}")

                if not budget_stop and _over_budget(
                        experiment, total_cost, total_runs, samples_per_candidate):
                    budget_stop = True
                    log("   budget reached — finishing in-flight variants, "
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
        log(f"gen {gen}: best variant {gen_best_fitness:.2f}  "
            f"({'improved' if improved else 'no improvement'}; champion {best_fitness:.2f})")
        store_state(folder, _state_dict(
            experiment, best_id, best_fitness, best_feedback, generations_done,
            total_cost, total_runs, "in_progress", history))

        if best_fitness >= experiment.target_fitness:
            stop_reason = "target_fitness_reached"
            break

    store_state(folder, _state_dict(
        experiment, best_id, best_fitness, best_feedback, generations_done,
        total_cost, total_runs, stop_reason, history))

    return LoopResult(
        best_id=best_id,
        best_fitness=best_fitness,
        best_artifact=champion_text,
        generations=history,
        total_cost_usd=total_cost,
        total_runs=total_runs,
        stop_reason=stop_reason,
    )
