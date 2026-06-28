"""The optimization loop.

Closes the cycle: evaluate the seed, then each generation refine the surviving
parents into N variants, evaluate them, and keep the best as the next
generation's population. Repeat until a stop condition fires.

Selection is **elitist population** hill-climbing:
- `population.size` candidates are carried between generations (1 = plain
  single-champion hill-climbing).
- `refiner.survivors_per_round` of them seed refinement each generation; the
  `refiner.variants_per_round` new variants are split across those parents.
- The next population is the top `population.size` of (old population + new
  variants) by fitness, so the best-so-far can never regress.

This is the stepping stone to genetic-algorithm mode (the population/selection
seam is here; crossover/mutation are not).

Stop conditions (whichever comes first):
- `stop.max_iterations` — a HARD cap on refine generations. Always set so the
  loop can never run unbounded. The CLI can override it.
- `stop.target_fitness` — stop early once the champion reaches it.
- `budget.max_cost_usd` / `budget.max_total_runs` / `budget.max_total_tokens` —
  stop if the next candidate would exceed a cap.

Progress is checkpointed to `results/state.json` after every generation so a
later run can resume (population and all).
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
class Member:
    """One candidate held in the population."""

    id: str
    text: str
    fitness: float
    feedback: str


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
    total_tokens: int
    stop_reason: str


def _over_budget(
    experiment: Experiment,
    total_cost: float,
    total_runs: int,
    total_tokens: int,
    samples_per_candidate: int,
) -> bool:
    """True if launching one more candidate would exceed a budget cap."""
    if experiment.max_cost_usd is not None and total_cost >= experiment.max_cost_usd:
        return True
    if (experiment.max_total_runs is not None
            and total_runs + samples_per_candidate > experiment.max_total_runs):
        return True
    if experiment.max_total_tokens is not None and total_tokens >= experiment.max_total_tokens:
        return True
    return False


def _split(total: int, k: int) -> list[int]:
    """Split `total` variants across `k` parents as evenly as possible."""
    base, extra = divmod(total, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def _feedback_text(result: CandidateResult) -> str:
    """Render a candidate's scores + judge critiques as refiner feedback."""
    lines = [f"Current fitness: {result.fitness:.1f} ({result.fitness_aggregate})", ""]
    for test in result.tests:
        lines.append(
            f"Test '{test.name}' (weight {test.weight:g}, {test.aggregate}): "
            f"score {test.score:.1f}, stdev {test.stdev:.1f}"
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
    population: list[Member],
    generations_done: int,
    total_cost: float,
    total_runs: int,
    total_tokens: int,
    stop_reason: str,
    history: list[Generation],
) -> dict:
    return {
        "experiment": experiment.name,
        "best_id": best_id,
        "best_fitness": best_fitness,
        "best_feedback": best_feedback,
        "population": [
            {"id": m.id, "fitness": m.fitness, "feedback": m.feedback} for m in population
        ],
        "generations_done": generations_done,
        "max_iterations": experiment.max_iterations,
        "target_fitness": experiment.target_fitness,
        "total_cost_usd": total_cost,
        "total_runs": total_runs,
        "total_tokens": total_tokens,
        "stop_reason": stop_reason,
        "history": [vars(g) for g in history],
    }


def _evaluate_generation(
    experiment: Experiment,
    tests: list[Test],
    specs: list[tuple[str, str]],
    gen: int,
    keep: bool,
    save_transcripts: bool,
    reporter: Reporter,
    samples_per_candidate: int,
    totals: dict,
) -> list[Member]:
    """Evaluate this generation's variants concurrently, up to max_parallel_runs.

    `specs` is a list of (parent_id, variant_text). Budget is checked as each
    candidate finishes (a natural boundary): once over budget we finish in-flight
    work but launch no more. `totals` (cost/runs/tokens) is mutated in this thread
    only, so accounting stays lock-free.
    """
    cap = max(1, experiment.max_parallel_runs)
    members: list[Member] = []
    pending = iter(enumerate(specs, start=1))
    budget_stop = False

    with ThreadPoolExecutor(max_workers=cap) as pool:
        inflight: dict = {}

        def submit_next() -> bool:
            for vi, (parent_id, vtext) in pending:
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
                totals["cost"] += vresult.total_cost_usd
                totals["tokens"] += vresult.total_tokens
                totals["runs"] += samples_per_candidate
                members.append(Member(cid, vtext, vresult.fitness, _feedback_text(vresult)))

            if not budget_stop and _over_budget(
                    experiment, totals["cost"], totals["runs"],
                    totals["tokens"], samples_per_candidate):
                budget_stop = True
                reporter.on_message("budget reached — finishing in-flight variants, "
                                    "launching no more this generation")
            if not budget_stop:
                while len(inflight) < cap and submit_next():
                    pass

    return members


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
    totals = {"cost": 0.0, "runs": 0, "tokens": 0}
    population: list[Member] = []

    prior = load_state(folder) if resume else None
    if prior:
        totals["cost"] = prior.get("total_cost_usd", 0.0)
        totals["runs"] = prior.get("total_runs", 0)
        totals["tokens"] = prior.get("total_tokens", 0)
        history = [Generation(**g) for g in prior.get("history", [])]
        generations_done = prior.get("generations_done", 0)
        best_id = prior.get("best_id")
        best_fitness = prior.get("best_fitness")
        best_feedback = prior.get("best_feedback", "")
        if best_id is None or best_fitness is None:
            raise ValueError(
                "results/state.json is missing best_id/best_fitness; "
                "rerun with --fresh to start over")
        # Rebuild the population from persisted members (artifact text read back
        # from each candidate folder). Legacy state without a population falls
        # back to the single champion.
        saved = prior.get("population") or [
            {"id": best_id, "fitness": best_fitness, "feedback": best_feedback}
        ]
        for m in saved:
            path = folder / "results" / "candidates" / m["id"] / artifact_filename
            if not path.exists():
                raise ValueError(
                    f"cannot resume: candidate artifact missing ({path}); "
                    "rerun with --fresh to start over")
            population.append(Member(m["id"], path.read_text(), m["fitness"], m.get("feedback", "")))
        reporter.on_resume(
            best_id=best_id, best_fitness=best_fitness,
            generations_done=generations_done, total_cost=totals["cost"])
    else:
        # Generation 0: the seed candidate.
        seed_id = f"gen00-{new_id()}"
        reporter.on_generation_start(gen=0, n_candidates=1)
        result = _evaluate_and_store(
            experiment, tests, experiment.artifact_text, seed_id, keep, save_transcripts,
            extra={"generation": 0, "parent_id": None}, reporter=reporter,
        )
        totals["cost"] += result.total_cost_usd
        totals["tokens"] += result.total_tokens
        totals["runs"] += samples_per_candidate
        best_id = seed_id
        best_fitness = result.fitness
        best_feedback = _feedback_text(result)
        population = [Member(seed_id, experiment.artifact_text, best_fitness, best_feedback)]
        generations_done = 0
        history.append(Generation(0, seed_id, best_fitness, True, result.total_cost_usd))
        reporter.on_generation_done(gen=0, best_fitness=best_fitness, improved=True)
        store_state(folder, _state_dict(
            experiment, best_id, best_fitness, best_feedback, population, 0,
            totals["cost"], totals["runs"], totals["tokens"], "in_progress", history))

    stop_reason = "max_iterations"
    for gen in range(generations_done + 1, max_iterations + 1):
        # Pre-generation stop checks.
        if best_fitness >= experiment.target_fitness:
            stop_reason = "target_fitness_reached"
            break
        if experiment.max_cost_usd is not None and totals["cost"] >= experiment.max_cost_usd:
            stop_reason = "cost_budget_reached"
            break
        if (experiment.max_total_runs is not None
                and totals["runs"] + samples_per_candidate > experiment.max_total_runs):
            stop_reason = "run_budget_reached"
            break
        if (experiment.max_total_tokens is not None
                and totals["tokens"] >= experiment.max_total_tokens):
            stop_reason = "token_budget_reached"
            break

        # Refine: split this round's variants across the surviving parents.
        parents = population[: experiment.survivors_per_round]
        shares = [s for s in _split(experiment.variants_per_round, len(parents)) if s > 0]
        reporter.on_refine(gen=gen, n_variants=sum(shares))

        specs: list[tuple[str, str]] = []   # (parent_id, variant_text)
        gen_cost = 0.0
        for parent, share in zip(parents, shares):
            try:
                ref = refine(
                    goal=experiment.goal_text,
                    artifact_text=parent.text,
                    feedback=parent.feedback,
                    n=share,
                    model=experiment.optimizer_model,
                    run_folder=experiment.folder,
                    suffix=experiment.artifact_path.suffix,
                    timeout_sec=experiment.refiner_timeout_sec,
                )
            except (RuntimeError, ValueError) as exc:
                reporter.on_message(f"refiner failed for {parent.id} ({exc}); skipping")
                continue
            totals["cost"] += ref.cost_usd
            totals["tokens"] += ref.tokens
            gen_cost += ref.cost_usd
            specs.extend((parent.id, vtext) for vtext in ref.variants)

        if not specs:
            # Every refine call failed: stop cleanly with the best-so-far intact.
            stop_reason = "refiner_failed"
            reporter.on_message("all refiner calls failed; stopping with best so far")
            break

        reporter.on_generation_start(gen=gen, n_candidates=len(specs))
        cost_before = totals["cost"] - gen_cost
        new_members = _evaluate_generation(
            experiment, tests, specs, gen, keep, save_transcripts,
            reporter, samples_per_candidate, totals)
        gen_cost = totals["cost"] - cost_before

        # Elitist selection: keep the best `population_size` of old + new.
        combined = sorted(population + new_members, key=lambda m: m.fitness, reverse=True)
        population = combined[: experiment.population_size]
        champion = population[0]

        gen_best = max(new_members, key=lambda m: m.fitness, default=None)
        gen_best_fitness = gen_best.fitness if gen_best else best_fitness
        improved = champion.fitness > best_fitness
        best_id, best_fitness, best_feedback = champion.id, champion.fitness, champion.feedback

        generations_done = gen
        history.append(Generation(
            gen, gen_best.id if gen_best else None, gen_best_fitness, improved, gen_cost))
        reporter.on_generation_done(gen=gen, best_fitness=best_fitness, improved=improved)
        store_state(folder, _state_dict(
            experiment, best_id, best_fitness, best_feedback, population, generations_done,
            totals["cost"], totals["runs"], totals["tokens"], "in_progress", history))

        if best_fitness >= experiment.target_fitness:
            stop_reason = "target_fitness_reached"
            break

    store_state(folder, _state_dict(
        experiment, best_id, best_fitness, best_feedback, population, generations_done,
        totals["cost"], totals["runs"], totals["tokens"], stop_reason, history))

    champion_text = population[0].text if population else experiment.artifact_text
    result = LoopResult(
        best_id=best_id,
        best_fitness=best_fitness,
        best_artifact=champion_text,
        generations=history,
        total_cost_usd=totals["cost"],
        total_runs=totals["runs"],
        total_tokens=totals["tokens"],
        stop_reason=stop_reason,
    )
    reporter.on_finish(result=result)
    return result
