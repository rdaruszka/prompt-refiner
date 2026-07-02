# Architecture

This document describes the intended design of the Prompt Evolver engine and the
reasoning behind the major decisions. It is a design spec, not a description of
existing code — the repo is greenfield. Keep it honest as implementation lands.

## Overview

Prompt Evolver is a small **engine** that operates on a self-contained **run
folder**. The engine never hardcodes experiment specifics; everything that
varies between optimization tasks lives in the run folder. This keeps the tool
reusable and lets experiments be versioned, shared, and resumed independently.

```
┌─────────────────────────────────────────────────────────────┐
│  Engine (prompt_evolver/)                                     │
│                                                              │
│   Config ─► Loop ─► Sampler ─► Runner ─► Judge ─► Aggregator │
│              ▲                                        │       │
│              └────────── Refiner ◄───────────────────┘       │
│                            │                                 │
│                          State (persist + resume)            │
└─────────────────────────────────────────────────────────────┘
                  ▲                              │
                  │ reads config + artifacts     │ writes results
                  ▼                              ▼
              Run folder  (portable, self-contained)
```

## Components

Each component sits behind a narrow interface so future variants are additive.

### Config (`config.py`)
Loads and validates the experiment `config.json` **and** every
`tests/<name>/config.json`, resolving referenced files (`goal.md`, per-test
rubrics, the artifact seed, per-test `seed/` dirs) and applying defaults (e.g.
all models → `claude-opus-4-8`). Enforces the config partition: orchestration
fields (refiner, population, stop, budget, parallelism) belong to the
experiment; evaluation fields (run setup, sampling, rubric) belong to a test.
CLI overrides for orchestration fields are layered on here
(CLI > experiment config > default). Fail loud on missing/invalid fields before
spending any money.

### Loop (`loop.py`)
Drives the optimization. Maintains the current population of candidate
artifacts and the generation history. Each iteration:
1. Ask the Sampler to score every un-scored candidate.
2. Check stop conditions (target score, max iterations, budget).
3. Select survivors and hand them to the Refiner to produce the next generation.

Owns enforcement of **budget** and **hard limits** — no other component may
launch runs without going through the loop's accounting.

### Sampler (`sampling.py`)
Computes a candidate's **fitness** via a two-level aggregation, since a
candidate is scored against multiple tests:

1. **Sample → test score.** For each test, run it **N times** (N from the *test*
   config) via the Runner, score each via the Judge, then aggregate the N sample
   scores using the test's mode:
   - `mean_variance` — average plus spread, so noisy/unstable prompts are
     visible and penalizable.
   - `pass_rate` — fraction of samples at/above a threshold; good for
     pass/fail-style goals.
2. **Test scores → fitness.** Combine the per-test scores using the experiment's
   `fitness.aggregate` (default `weighted_mean`, using each test's `weight`).

Multiple sampling is non-negotiable: a single run can pass or fail by luck and
produce a false benchmark. The two levels map cleanly onto the config partition
— the test owns its sample count and sample-aggregation; the experiment owns how
tests combine.

### Runner (`runner/`)
Executes one candidate artifact against the test environment and returns the
output/transcript. Default (and currently only) implementation: **headless
Claude Code CLI**.

- Each run gets a **fresh sandbox**: copy the test's `seed/` dir into a
  throwaway working directory (`runs/<uuid>/`), run there, capture results, then
  delete it. This isolates file-mutating prompts from one another and from the
  run folder. UUID names prevent collisions across parallel runs; a `--keep-runs`
  debug flag can retain them.
- The candidate artifact is injected according to its declared `type` (e.g. a
  system prompt is passed as the system prompt; a `CLAUDE.md` is written into
  the sandbox root; a slash command file is placed in `.claude/commands/`).
- Runs are subprocesses. A whole generation's samples (every candidate × test ×
  sample) share one thread pool bounded by `budget.max_parallel_runs`, so
  same-test samples and separate candidates all overlap under one cap.
- Why CLI over raw API: the deployment target is Claude Code's agentic tool
  loop. Optimizing against a bare Messages API call would optimize the wrong
  thing. The interface stays open so an API runner can be added later for
  cheaper/faster non-agentic experiments.

### Judge (`judge/`)
LLM-as-judge. Given a run's output/transcript, the goal, and the rubric,
returns a numeric score (and a written critique used by the Refiner). Default
model: Opus. Keep the scorer behind an interface so programmatic checks or a
hybrid scorer can be slotted in later without touching the loop.

### Refiner (`refiner/`)
LLM optimizer. Given the current artifact(s), the judge's aggregated
scores/critiques, and the goal, proposes **several** revised variants per round
(fan-out), not just one. The loop keeps the best performers.

This fan-out is the seam for a future **genetic-algorithm** mode: the same
"produce a new generation from the scored current generation" shape extends to
population selection + mutation/crossover. Don't build full GA now, but don't
design it out either.

### State (`state.py`)
Persists everything into `results/` so experiments are resumable and auditable.
Storage is **candidate-centric** (the artifact is stored once per candidate, not
duplicated per sample):
- `state.json` — generation history, best-so-far, the current **population**
  (member ids + fitness + feedback), cumulative cost / runs / tokens, and enough
  to resume mid-experiment (the population is rebuilt by reading each member's
  artifact back from its candidate folder).
- `candidates/<id>/` — per candidate: the artifact (once), `results.json`
  (fitness + per-test + per-sample scores), and opt-in `transcripts/` sidecars.

On startup, if `results/state.json` exists, resume from it rather than starting
cold — this is the "start from a more advanced state" requirement.

## Cost & safety

LLM optimization fans out multiplicatively:
`iterations × candidates × tests × samples_per_test` paid runs, each an agentic
Claude Code session (the multi-test dimension makes this grow faster than it
first appears). Cost is treated as a correctness concern:

- `budget.max_parallel_runs` caps concurrency.
- `budget.max_cost_usd`, `budget.max_total_runs`, and `budget.max_total_tokens`
  each stop launching new candidates once reached (checked as each sample
  finishes; already-started candidates run to completion so no record is
  partial).
- `stop.max_iterations` is a hard backstop independent of score.
- `--dry-run` runs the whole loop with every LLM call faked, spending no tokens.

Sandboxes are throwaway and isolated; headless runs should be confined to their
sandbox dir.

## Open questions / future work

- **Hybrid/programmatic scoring** — deterministic checks (tests pass, files
  exist) combined with the LLM judge. The scorer seam (`judge.type` → registry)
  is in place; only the `llm` scorer is implemented.
- **API runner** — cheaper non-agentic experiments. The runner seam
  (`run.type` → registry) is in place; only `claude_code_cli` is implemented.
- **Genetic-algorithm mode** — the population/selection seam exists (elitist
  population, survivors seed each round); crossover/mutation operators are not
  built.
- **Multi-file targets** — tuning several artifacts at once (`target` as a list).
