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
    SampleResult,
    aggregate_candidate,
    candidate_record,
    collect_transcripts,
    run_sample,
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
class CandidateSpec:
    """One candidate to evaluate this generation, before its samples run."""

    id: str
    text: str
    parent_id: str | None
    variant_index: int | None
    generation: int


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


def _store_candidate(
    experiment: Experiment,
    spec: CandidateSpec,
    result: CandidateResult,
    save_transcripts: bool,
) -> None:
    """Persist one finished candidate's lean record (+ opt-in transcripts)."""
    artifact_filename = f"artifact{experiment.artifact_path.suffix}"
    extra: dict = {"generation": spec.generation, "parent_id": spec.parent_id}
    if spec.variant_index is not None:
        extra["variant_index"] = spec.variant_index
    transcripts = collect_transcripts(result) if save_transcripts else None
    record = candidate_record(
        experiment, spec.id, artifact_filename, result,
        with_transcripts=save_transcripts, extra=extra,
    )
    store_candidate(
        experiment.folder, spec.id, spec.text, artifact_filename, record, transcripts)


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


def _run_generation(
    experiment: Experiment,
    tests: list[Test],
    specs: list[CandidateSpec],
    keep: bool,
    save_transcripts: bool,
    reporter: Reporter,
    totals: dict,
) -> list[tuple[CandidateSpec, CandidateResult]]:
    """Evaluate a generation's candidates through ONE shared sample pool.

    Every candidate x test x sample is a work item; up to `max_parallel_runs`
    run at once — so a test's N samples run concurrently *and* candidates
    overlap, all under the single cap. Candidates stay atomic: a candidate is
    aggregated + stored only when its last sample lands.

    Budget is checked as each sample completes (its true cost/tokens are then
    known). Once over budget we finish every *already-started* candidate but
    start no new one — so the record for any evaluated candidate is always
    complete. Work items are in candidate order, so a not-yet-started candidate
    only appears after all started ones are fully submitted; skipping it stops
    the round cleanly. `totals` is mutated only on this thread (lock-free).
    """
    cap = max(1, experiment.max_parallel_runs)
    samples_per_candidate = sum(t.sample_count for t in tests)

    # Flat work list in candidate order: (candidate_index, test, sample_index).
    work = [
        (si, test, i)
        for si in range(len(specs))
        for test in tests
        for i in range(1, test.sample_count + 1)
    ]
    work_iter = iter(work)

    collected: dict[int, dict[str, list[SampleResult]]] = {
        si: {t.name: [] for t in tests} for si in range(len(specs))
    }
    remaining = {si: samples_per_candidate for si in range(len(specs))}
    started: set[int] = set()
    results: list[tuple[CandidateSpec, CandidateResult]] = []
    budget_stop = False

    with ThreadPoolExecutor(max_workers=cap) as pool:
        inflight: dict = {}   # future -> (candidate_index, test, sample_index)

        def submit_next() -> bool:
            for si, test, i in work_iter:
                if si not in started:
                    # Starting a new candidate is the budget-gated action; its
                    # in-flight peers still finish. All later work is other
                    # not-started candidates, so bailing here stops the round.
                    if budget_stop:
                        return False
                    started.add(si)
                    reporter.on_candidate_start(
                        candidate_id=specs[si].id, sample_total=samples_per_candidate)
                fut = pool.submit(run_sample, experiment, test, specs[si].text, i, keep)
                inflight[fut] = (si, test, i)
                return True
            return False

        while len(inflight) < cap and submit_next():
            pass

        while inflight:
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done:
                si, test, i = inflight.pop(fut)
                sample = fut.result()
                totals["cost"] += sample.subject_cost_usd + sample.judge_cost_usd
                totals["tokens"] += sample.tokens
                totals["runs"] += 1
                collected[si][test.name].append(sample)
                remaining[si] -= 1
                spec = specs[si]
                reporter.on_sample_done(
                    candidate_id=spec.id, test_name=test.name,
                    sample_index=i, sample_count=test.sample_count,
                    score=sample.score, is_error=sample.is_error,
                    rate_limited=sample.rate_limited,
                )
                if remaining[si] == 0:
                    cresult = aggregate_candidate(experiment, tests, collected[si])
                    _store_candidate(experiment, spec, cresult, save_transcripts)
                    reporter.on_candidate_done(
                        candidate_id=spec.id, fitness=cresult.fitness,
                        cost_usd=cresult.total_cost_usd)
                    results.append((spec, cresult))

            if not budget_stop and _over_budget(
                    experiment, totals["cost"], totals["runs"],
                    totals["tokens"], samples_per_candidate):
                budget_stop = True
                reporter.on_message("budget reached — finishing in-flight candidates, "
                                    "launching no more this generation")

            while len(inflight) < cap and submit_next():
                pass

    return results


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
        # Generation 0: the seed candidate (its samples run concurrently too).
        seed_id = f"gen00-{new_id()}"
        reporter.on_generation_start(gen=0, n_candidates=1)
        seed_spec = CandidateSpec(
            id=seed_id, text=experiment.artifact_text,
            parent_id=None, variant_index=None, generation=0)
        seed_results = _run_generation(
            experiment, tests, [seed_spec], keep, save_transcripts, reporter, totals)
        if not seed_results:
            raise RuntimeError("seed evaluation produced no result")
        result = seed_results[0][1]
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

        specs: list[CandidateSpec] = []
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
            for vtext in ref.variants:
                vi = len(specs) + 1
                specs.append(CandidateSpec(
                    id=f"gen{gen:02d}-v{vi}-{new_id()}", text=vtext,
                    parent_id=parent.id, variant_index=vi, generation=gen))

        if not specs:
            # Every refine call failed: stop cleanly with the best-so-far intact.
            stop_reason = "refiner_failed"
            reporter.on_message("all refiner calls failed; stopping with best so far")
            break

        reporter.on_generation_start(gen=gen, n_candidates=len(specs))
        cost_before = totals["cost"] - gen_cost
        gen_results = _run_generation(
            experiment, tests, specs, keep, save_transcripts, reporter, totals)
        new_members = [
            Member(spec.id, spec.text, r.fitness, _feedback_text(r))
            for spec, r in gen_results
        ]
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
