# Run Folder & Config Schema

A **run folder** is a portable, self-contained directory that fully defines one
optimization experiment. You point the engine at it; the engine reads the
config, runs the loop, and writes results back into the same folder.

Configuration is split along a deliberate seam:

- **Experiment config** (`config.json`) owns **orchestration** — what's being
  tuned, the refiner/population, stop conditions, parallelism, and budget. These
  are the search-level knobs, and the ones the CLI can override at launch.
- **Each test** (`tests/<name>/config.json`) owns its own **evaluation** — how
  to set up and run that test, how to judge it, and **how many samples to run to
  get a stable judgment for that test**.

A candidate is scored against **every** test. Adding a test broadens the
definition of "good."

> This schema is a design target for the greenfield engine. Fields may shift as
> implementation lands — update this doc and the example when they do.

## Layout

```
my-experiment/
├── config.json              # experiment / orchestration config
├── goal.md                  # overall natural-language goal, fed to the refiner
├── artifacts/               # seed artifact(s) being tuned
│   └── system-prompt.md
├── tests/                   # one subfolder per test; a candidate runs against ALL
│   ├── refactor/
│   │   ├── config.json      # how to run + judge this test; samples for this test
│   │   ├── rubric.md         # judge rubric (or inline in config.json)
│   │   └── seed/             # files copied fresh into each run's sandbox
│   └── bugfix/
│       ├── config.json
│       ├── rubric.md
│       └── seed/
├── runs/                    # WRITTEN BY THE TOOL — ephemeral per-run sandboxes
│   └── <uuid>/               # one throwaway workdir per run; auto-cleaned
└── results/                 # WRITTEN BY THE TOOL — durable
    ├── state.json            # resume checkpoint: generations, best-so-far, cost
    └── candidates/           # one folder per candidate
        └── gen0-<id>/
            ├── artifact/     # the tuned item(s) for this candidate
            └── results.json  # per-test, per-sample scores + aggregate fitness
```

Everything except `runs/` and `results/` is authored by you. The tool owns those
two: `runs/` holds throwaway sandboxes (created per run, cleaned up as each run
completes), and `results/` is the durable record that makes an experiment
resumable.

## Scoring hierarchy

```
candidate
  └─ for each TEST:
       └─ run N samples (N defined by the test)
            └─ judge each sample            → sample scores
       └─ aggregate samples                 → TEST score   (mean+variance | pass_rate)
  └─ aggregate test scores                  → FITNESS       (weighted_mean | ...)
```

Two aggregation steps, configured in two places: sample→test lives in the **test
config** (the test owns its sampling); test→fitness lives in the **experiment
config** (the search owns how tests combine).

## Experiment `config.json`

```json
{
  "name": "improve-refactor-prompt",
  "goal": "goal.md",

  "target": {
    "id": "system_prompt",
    "path": "artifacts/system-prompt.md",
    "type": "system_prompt"
  },

  "models": {
    "subject": "claude-opus-4-8",
    "judge": "claude-opus-4-8",
    "optimizer": "claude-opus-4-8"
  },

  "refiner": {
    "strategy": "feedback_hillclimb",
    "variants_per_round": 4,
    "survivors_per_round": 2
  },

  "population": {
    "size": 1
  },

  "fitness": {
    "aggregate": "weighted_mean"
  },

  "stop": {
    "target_fitness": 90,
    "max_iterations": 10
  },

  "budget": {
    "max_parallel_runs": 4,
    "max_cost_usd": 25.0,
    "max_total_runs": 500,
    "max_total_tokens": 5000000
  }
}
```

### Field reference — experiment

- `name` — human label for the experiment.
- `goal` — path to a markdown file describing overall success; fed to the refiner
  (each test additionally has its own rubric).
- `target` — the artifact being optimized. This is what makes the tool
  artifact-agnostic.
  - `id` — stable identifier used in results, and the filename stem when the
    artifact is injected as a file (e.g. `slash_command` → `.claude/commands/<id>.md`).
  - `path` — seed file (relative to the run folder).
  - `type` — how the runner injects it (all implemented): `system_prompt`
    (passed as `--system-prompt`), `user_prompt` (replaces the test's task
    prompt), `claude_md` (written as `CLAUDE.md`), `slash_command`
    (`.claude/commands/<id>.md`), `subagent` (`.claude/agents/<id>.md`), `skill`
    (`.claude/skills/<id>/SKILL.md`), `file` (written at `dest`).
  - `dest` — for `type: file`, the sandbox-relative path to write to (defaults
    to `<id>.md`). (`target` may become a list if a project tunes several files
    at once — not yet supported.)
- `models` — default models for each role; tests may override `subject`/`judge`.
  Default all `claude-opus-4-8`.
- `refiner` — optimizer settings: `strategy`, `variants_per_round` (fan-out
  width per round, split across the surviving parents), `survivors_per_round`
  (how many population members seed refinement each round).
- `population.size` — number of candidates carried between generations. `1` is
  plain single-champion hill-climbing; larger values keep a population (elitist
  top-N of old + new each round) and are the stepping stone toward
  genetic-algorithm mode.
- `fitness.aggregate` — how test scores combine into one number: `weighted_mean`
  (default; per-test weights), `mean` (unweighted), or `min` (worst-case test —
  a candidate is only as good as its weakest test).
- `stop` — `target_fitness` (stop early once reached) and `max_iterations`
  (hard cap on generations).
- `budget` — `max_parallel_runs` (concurrency cap), `max_cost_usd`,
  `max_total_runs`, and `max_total_tokens` (each a hard cap that stops launching
  new candidates once reached). `est_cost_per_run_usd` (default 0.05) only
  calibrates the `--estimate` preflight; it does not affect a real run. These
  are the resource knobs the CLI most often overrides.

## Test `config.json` (`tests/<name>/config.json`)

```json
{
  "name": "refactor",
  "weight": 1.0,

  "run": {
    "type": "claude_code_cli",
    "seed": "seed/",
    "task_prompt": "Refactor the code in src/ for readability without changing behavior. The tests in tests/ must still pass.",
    "subject_model": "claude-opus-4-8",
    "permission_mode": "bypassPermissions",
    "timeout_sec": 600
  },

  "samples": {
    "count": 5,
    "aggregate": "mean_variance",
    "pass_threshold": 80
  },

  "judge": {
    "model": "claude-opus-4-8",
    "rubric": "rubric.md",
    "scale": [0, 100]
  }
}
```

### Field reference — test

- `name` — test label, used in results.
- `weight` — relative weight when test scores combine into fitness (for
  `weighted_mean`). Defaults to `1.0`.
- `run` — how to execute the test:
  - `type` — runner; `claude_code_cli` for now.
  - `seed` — directory copied fresh into each run's sandbox (`runs/<uuid>/`).
  - `task_prompt` — the task given to the subject in the sandbox.
  - `subject_model` — optional override of the experiment's subject model.
  - `permission_mode` — Claude Code headless permission handling.
  - `timeout_sec` — per-run wall-clock cap.
- `samples` — **how many times to run this test to judge it** (the per-test
  setting the experiment does *not* control):
  - `count` — number of stochastic samples (always > 1).
  - `aggregate` — `mean_variance` (mean + stdev of sample scores) or `pass_rate`
    (fraction of samples at/above `pass_threshold`, expressed as a 0-100
    percentage so it stays comparable when tests combine into fitness).
  - `pass_threshold` — score bar for `pass_rate` (required when aggregate is
    `pass_rate`).
- `judge` — LLM-as-judge for this test:
  - `type` — scorer kind; `llm` for now (the seam is open for programmatic /
    hybrid scorers).
  - `model` — optional override of the experiment's judge model.
  - `rubric` — path to a rubric file, or an inline rubric string.
  - `scale` — numeric score range `[min, max]`.

## CLI overrides

The experiment's **orchestration** settings can be overridden at launch without
editing `config.json` — useful for quick cheap dry runs vs. full runs. Anything
under `stop`, `budget`, `population`, and `refiner` is overridable, e.g.:

```
evolve ./my-experiment \
  --max-iterations 3 \
  --max-parallel-runs 2 \
  --population-size 1 \
  --max-cost-usd 5
```

Overridable flags: `--max-iterations`, `--target-fitness`, `--max-parallel-runs`,
`--max-cost-usd`, `--max-total-runs`, `--max-total-tokens`, `--population-size`,
`--variants-per-round`, `--survivors-per-round`. Use `--estimate` to preview the
projected run count and rough cost without executing anything.

Precedence: **CLI flag > experiment config > built-in default.** Test-level
evaluation settings (sampling, rubric, task) are intrinsic to the test and are
not CLI-overridable. (Exact flag names finalized when the CLI is scaffolded.)

## Runs directory

`runs/<uuid>/` is a throwaway sandbox created for a single run: the test's `seed`
is copied in, the candidate artifact is injected per its `type`, the subject runs
there, the judge reads the result, and the directory is deleted once the run is
recorded. UUID names prevent collisions across parallel runs. A debug flag
(e.g. `--keep-runs`) can retain them for inspection.

## Resuming

If `results/state.json` exists, the engine resumes that experiment — continuing
the generation history and best-so-far rather than starting from the seed. To
start fresh, delete (or move) `results/`.
