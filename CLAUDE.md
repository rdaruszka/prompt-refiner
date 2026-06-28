# Prompt Evolver

Automated prompt builder/refiner. It takes an initial prompt (or other
instruction artifact), runs it against a configurable test environment, judges
the results, and iteratively rewrites the prompt to improve the score — looping
until a target quality is reached or a work/cost limit is hit.

The primary target is **prompts for Claude Code itself** (system prompts,
`CLAUDE.md` files, slash commands, subagent definitions), but the design stays
artifact-agnostic so it can optimize arbitrary instruction text.

> **Status:** The core loop works end to end — `evolve <run-folder>` evaluates
> the seed, then refines → evaluates → selects across generations until the
> target fitness, `stop.max_iterations`, or budget is hit, checkpointing to
> `results/state.json` for resume. Candidate evaluations run concurrently up to
> `budget.max_parallel_runs`. Selection is **elitist population** hill-climbing:
> `population.size` candidates carry between generations and
> `refiner.survivors_per_round` of them seed each round (size 1 = plain
> single-champion). Sample aggregation supports `mean_variance` and `pass_rate`;
> fitness aggregation supports `weighted_mean`/`mean`/`min`. Budget caps cost,
> runs, **and tokens**; `--estimate` prices a run without executing it. Full
> genetic-algorithm mode (crossover/mutation) is still to come. Keep this file
> and the `docs/` set in sync with reality as you build.

## The core loop

1. **Seed** — start from an initial artifact (the prompt/instructions to improve)
   and a goal.
2. **Run** — a candidate is evaluated against **one or more tests**. Each test
   is executed **N times** (N is defined by that test) in isolated sandboxes,
   because LLMs are stochastic and a single run gives a noisy/false benchmark.
3. **Judge** — an LLM-as-judge scores each individual run against that test's
   rubric.
4. **Aggregate (two levels)** — first combine a test's N sample scores into one
   **test score** (mean + variance, or pass-rate). Then combine all the test
   scores into one **candidate fitness** (weighted mean by default; swappable).
5. **Refine** — an LLM optimizer reads the current artifact, the judges'
   scores/critiques, and the goal, then proposes several variant artifacts
   (fan-out). The best survive.
6. **Repeat** from step 2 until a stop condition: target score reached, max
   iterations, or budget exhausted.
7. **Persist** — write all results back into the run folder so a later
   invocation resumes from a more advanced state instead of starting cold.

The variant fan-out in step 5 is deliberately a stepping stone toward a future
**genetic-algorithm** mode (a population of prompts that are scored, selected,
and mutated/crossed each generation). Keep the population/selection seam clean
so that upgrade doesn't require a rewrite — but full GA is out of initial scope.

## Key design decisions

These are settled; don't relitigate them without a reason. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for rationale.

- **Language/runtime:** Python (chosen for the LLM-orchestration ecosystem and
  scoring math; the runner is a subprocess so the language is otherwise free).
- **Runner:** headless Claude Code CLI (`claude -p ...`). This exercises the
  real agentic tool loop, which is the actual deployment target — not just a
  raw API call. Each run gets a **fresh throwaway sandbox** (a copy of a seed
  fixture), auto-cleaned, so prompts that edit files can't contaminate each
  other.
- **Judge:** LLM-as-judge only, rubric-based, for now. (Programmatic/hybrid
  scoring is a likely later addition — keep the scorer behind an interface.)
- **Refiner:** LLM optimizer with judge-feedback hill-climbing **plus** variant
  fan-out per round.
- **Artifacts are configurable:** different optimization projects target
  different components (a system prompt, a `CLAUDE.md`, a user prompt, a skill,
  a slash command file, or arbitrary files). The tool treats "what is being
  optimized" as data declared by the run folder, not a hardcoded assumption.
- **Config is partitioned:** experiment `config.json` owns search orchestration
  (refiner, population, stop, parallelism, budget); each test owns its own
  evaluation (setup, rubric, sample count). A candidate is scored against every
  test, then test scores combine into one fitness.
- **CLI can override orchestration:** stop conditions, parallel-run count,
  population size, iteration/cost caps, etc. can be overridden at launch.
  Precedence is CLI flag > experiment config > built-in default.
- **Models:** subject (runs the prompt), judge, and optimizer are independently
  configurable per project; **all default to Opus** (`claude-opus-4-8`).
- **Config format:** JSON, inside a portable, self-contained **run folder**.
- **Budget controls:** max parallel runs, per-experiment cost/token cap, hard
  iteration + sample limits, and a dry-run estimate mode. LLM runs get
  expensive fast — these are first-class, not afterthoughts.

## The "run folder" model

The tool itself is a thin engine. Each optimization experiment lives in its own
**run folder** that the tool is pointed at. The folder is self-contained and
portable, and splits configuration along a deliberate seam:

- **Experiment config (`config.json`)** owns *orchestration*: what artifact is
  being tuned, the refiner/population settings, stop conditions, parallelism,
  and budget. These are the search-level knobs, and the ones the CLI can
  override at launch.
- **Each test (`tests/<name>/config.json`)** owns its own *evaluation*: how to
  set up and run the test, its judge rubric, and how many samples to run to get
  a stable judgment for that test.

A candidate is scored against **every test**, so adding a test broadens what
"good" means. The tool writes all results back into the same folder so the
experiment accumulates state across invocations.

```
my-experiment/
├── config.json          # experiment/orchestration config (see docs/RUN_FOLDER.md)
├── goal.md              # overall natural-language goal, fed to the refiner
├── artifacts/           # seed artifact(s) being tuned
│   └── system-prompt.md
├── tests/               # one subfolder per test; a candidate runs against ALL
│   ├── refactor/
│   │   ├── config.json  # how to run + judge THIS test; samples for THIS test
│   │   ├── rubric.md     # judge rubric (or inline in config.json)
│   │   └── seed/         # files copied fresh into each run's sandbox
│   └── bugfix/
│       └── ...
├── runs/                # WRITTEN BY THE TOOL — ephemeral per-run sandboxes
│   └── <uuid>/           # one throwaway workdir per run; auto-cleaned
└── results/             # WRITTEN BY THE TOOL — durable
    ├── state.json       # resume checkpoint: generations, best-so-far, cost
    └── candidates/       # one folder per candidate: tuned artifact + scores
        └── gen0-<id>/
            ├── artifact/
            └── results.json
```

Full schema and a worked example: [docs/RUN_FOLDER.md](docs/RUN_FOLDER.md).
An example experiment lives in [examples/](examples/).

## Repo layout

Built so far (single modules, not yet subpackages):

```
prompt_evolver/          # the Python package (engine)
  cli.py                 # `evolve` entrypoint + orchestration overrides + --estimate
  config.py              # run-folder config loading + fail-loud validation
  runner.py              # executes a sample (headless Claude Code CLI) + sandbox + artifact injection + runner seam
  judge.py               # LLM-as-judge scoring (transcript + folder state) + scorer seam
  sampling.py            # aggregation: samples->test score (mean_variance|pass_rate), tests->fitness (weighted_mean|mean|min)
  evaluate.py            # candidate analysis: all tests x N samples -> fitness
  refiner.py             # one optimizer call -> N distinct variant artifacts
  loop.py                # optimization loop: refine/evaluate/select (elitist population) + stop/budget
  report.py              # progress reporting: live Rich UI + plain-console fallback
  estimate.py            # cost/run-count preflight (--estimate): price a run without executing
  dryrun.py              # process-wide fake-LLM toggle for token-free UI testing
  state.py               # results persistence (candidate-centric) + resume
docs/                    # design docs (this folder)
examples/                # example run folders
```

The only runtime dependency is `rich` (the live UI).

Parallelism: candidate evaluations within a generation run concurrently in a
thread pool sized by `budget.max_parallel_runs` (default 1). The budget is
checked as each candidate finishes — a natural completion point (gather →
evaluate → store) — so going over stops launching new candidates but lets
in-flight ones finish. Rate-limit throttling is detected and surfaced as an
alert, not treated as fatal.

Selection: elitist population hill-climbing. `population.size` candidates carry
between generations; `refiner.survivors_per_round` of them seed each round, with
`variants_per_round` split across them; the next population is the top
`population.size` of (old population + new variants), so the best-so-far never
regresses. `population.size: 1` reduces to single-champion.

Seams: runner (`run.type`), scorer (`judge.type`), and both aggregators dispatch
by name so an API runner, a programmatic/hybrid scorer, or a new aggregator is
additive — register it and reference it from config; no loop changes.

Planned / not yet built: full genetic-algorithm mode (crossover/mutation — the
population/selection seam is in place, the genetic operators are not),
parallelism *within* a candidate (its samples still run sequentially), and the
non-LLM scorer/runner implementations the seams are ready for.

## Conventions

- Keep the **engine** (`prompt_evolver/`) free of experiment-specific logic;
  anything that varies per experiment belongs in a run folder's `config.json`
  or referenced files.
- Every component that has an obvious future variant — runner, judge, refiner,
  aggregator, selection strategy — should sit behind a small interface so the
  swap (e.g. hybrid scoring, full GA) is additive.
- Treat cost as a correctness concern: no code path should be able to launch an
  unbounded number of paid runs. Respect the budget config everywhere.
- Persist a **lean** record per run by default (inputs, score, justification,
  models, cost, output preview, folder file list) — enough to identify and
  compare results without bloating storage. Full transcripts, complete outputs,
  and folder-content dumps are **opt-in** (e.g. `--save-transcript`) and written
  to sidecar files, since they are large and the refiner consumes the
  score/critique, not raw transcripts.

## Commands

Install the engine in editable mode, then point `evolve` at a run folder:

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                 # editable install; `.[dev]` adds pytest

evolve ./my-experiment           # run the full optimization loop
evolve ./my-experiment --max-iterations 0   # just evaluate the seed (no refine)
evolve ./my-experiment --estimate           # price the run; execute nothing
evolve ./my-experiment --fresh   # ignore results/state.json; start over
```

Flags (orchestration overrides follow CLI > config > default):

- `--max-iterations N` — override `stop.max_iterations` (the "don't loop more
  than X times" cap). `0` evaluates the seed only.
- `--target-fitness`, `--max-parallel-runs`, `--max-cost-usd`, `--max-total-runs`,
  `--max-total-tokens`, `--population-size`, `--variants-per-round`,
  `--survivors-per-round` — override the matching `stop`/`budget`/`population`/
  `refiner` config field for this launch.
- `--estimate` — preflight: print projected candidates, sample runs, LLM
  invocations, and rough cost from the config, then exit **without running
  anything**. Distinct from `--dry-run` (which fakes execution); `--estimate`
  executes nothing at all. Calibrate cost via `budget.est_cost_per_run_usd`.
- `--dry-run` — fake every LLM call (a 1-5s sleep + placeholder result) so the
  whole loop and live UI run without spending tokens. For testing/UI work.
- `--plain` — plain line-by-line logging instead of the live Rich UI (also the
  automatic choice when output isn't a TTY, e.g. piped or in CI).
- `--fresh` — ignore an existing `results/state.json` and start a new run.
  Without it, a run **resumes** from the last checkpoint.
- `--keep-runs` — keep the throwaway sandboxes for inspection.
- `--save-transcripts` — also write each sample's full transcript/output to
  per-candidate sidecar files (otherwise only a lean record is stored).

By default `evolve` shows a **live status panel** (current generation, candidates
done/total, each running candidate's sample progress, best fitness, cost,
rate-limit alerts) that updates in place.

The loop stops on the first of: `stop.target_fitness` reached,
`stop.max_iterations` generations, or a `budget` cap (`max_cost_usd` /
`max_total_runs` / `max_total_tokens`).
