# Prompt Evolver

Automated prompt builder and refiner. Point it at a self-contained *run folder*
that defines a goal, a starting prompt, a test environment, and a judging
rubric — and it iteratively rewrites the prompt to maximize the score, running
multiple stochastic samples per candidate and looping until it hits a quality
target or a budget limit.

The first-class use case is improving prompts for **Claude Code** (system
prompts, `CLAUDE.md` files, slash commands, subagent definitions), but the
engine treats the optimized artifact as configurable data, so it generalizes to
any instruction text.

## How it works

```
seed prompt ──► run N× in sandbox ──► judge each ──► aggregate score
     ▲                                                      │
     │                                                      ▼
  pick best ◄── LLM optimizer proposes variants ◄── feedback + goal
```

Each candidate prompt is run against **every test** in the run folder; each test
is sampled **N times** in a fresh throwaway sandbox (LLMs are stochastic, so one
run is a noisy benchmark). An LLM-as-judge scores each sample against the test's
rubric. Sample scores aggregate into a test score, test scores aggregate into a
single candidate *fitness*, and an LLM optimizer reads the scores and critiques
to propose improved variants. The loop continues until the target fitness is
reached, the iteration cap is hit, or the cost/run/token budget is exhausted.
All results are written back into the run folder, so the next invocation
**resumes** from the last checkpoint instead of starting cold.

See **[CLAUDE.md](CLAUDE.md)** for the full design and decisions, and
**[docs/](docs/)** for the [architecture](docs/ARCHITECTURE.md) and the
[run-folder schema](docs/RUN_FOLDER.md).

## Requirements

- **Python ≥ 3.11**
- **[Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code)** installed
  and authenticated — the runner shells out to headless `claude -p`, and the
  judge and optimizer are LLM calls. Make sure `claude` is on your `PATH` and you
  can run it non-interactively before starting a real (non-`--dry-run`) loop.

> ⚠️ **This spends money.** Every sample, judge, and optimizer step is a real
> model call, and the loop multiplies them (candidates × tests × samples ×
> generations). Use `--dry-run` to exercise the loop without spending tokens,
> and the budget caps below to put a hard ceiling on cost.

## Install

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e .          # editable install; `pip install -e .[dev]` adds pytest
```

The only runtime dependency is `rich` (the live status UI).

## Usage

Point `evolve` at a run folder (an example lives in
[examples/refactor-quality](examples/refactor-quality)):

```sh
evolve ./my-experiment                       # run the full optimization loop
evolve ./my-experiment --max-iterations 0    # just evaluate the seed (no refine)
evolve ./my-experiment --dry-run             # fake every LLM call (no tokens spent)
evolve ./my-experiment --fresh               # ignore results/state.json; start over
```

By default `evolve` shows a live status panel (current generation, candidates
done/total, each running candidate's sample progress, best fitness, cost, and
rate-limit alerts) that updates in place.

### A run folder

Each experiment is a portable, self-contained folder the tool is pointed at:

```
my-experiment/
├── config.json          # orchestration: artifact, refiner, population, stop, budget
├── goal.md              # natural-language goal, fed to the optimizer
├── artifacts/           # the seed artifact(s) being tuned
├── tests/               # one subfolder per test; a candidate runs against ALL
│   └── <name>/
│       ├── config.json  # how to run + judge THIS test; sample count
│       ├── rubric.md    # judge rubric
│       └── seed/        # files copied fresh into each run's sandbox
├── runs/                # written by the tool — ephemeral per-run sandboxes
└── results/             # written by the tool — state.json + per-candidate scores
```

`config.json` owns the search-level knobs (what's being tuned, refiner,
population, stop conditions, parallelism, budget); each test owns its own
evaluation (setup, rubric, sample count). See
[docs/RUN_FOLDER.md](docs/RUN_FOLDER.md) for the full schema and a worked example.

### Scaffolding a run folder with Claude Code

You can hand-write a run folder, but the fastest way to start a new experiment
is to let Claude Code generate the config, rubrics, and seed fixtures from a
plain-language description of what you're tuning and how it should be tested,
then review what it produced before spending anything. See
[docs/SCAFFOLDING.md](docs/SCAFFOLDING.md) for a starting prompt and a
pre-flight checklist.

### Flags

Orchestration overrides follow **CLI flag > experiment config > built-in default**.

| Flag | Effect |
| --- | --- |
| `--max-iterations N` | Override `stop.max_iterations`. `0` evaluates the seed only. |
| `--target-fitness F` | Stop once a candidate reaches fitness `F`. |
| `--max-parallel-runs N` | Cap concurrent candidate evaluations. |
| `--max-cost-usd C` | Budget cap: stop launching candidates past `C` dollars. |
| `--max-total-runs N` | Budget cap: total sample runs. |
| `--max-total-tokens N` | Budget cap: total tokens. |
| `--population-size N` | Candidates carried between generations (`1` = single-champion). |
| `--variants-per-round N` | Variants the optimizer proposes each round. |
| `--survivors-per-round N` | Survivors that seed each refine round. |
| `--dry-run` | Fake every LLM call (a short sleep + placeholder) — no tokens spent. |
| `--plain` | Plain line-by-line logging instead of the live UI (auto when not a TTY). |
| `--fresh` | Ignore `results/state.json` and start over (default is to resume). |
| `--keep-runs` | Keep the throwaway sandboxes for inspection. |
| `--save-transcripts` | Also write each sample's full transcript to per-candidate sidecar files. |

The loop stops on the first of: `stop.target_fitness` reached,
`stop.max_iterations` generations, or a `budget` cap
(`max_cost_usd` / `max_total_runs` / `max_total_tokens`).

## License

This project is released into the **public domain** under
[The Unlicense](LICENSE). Short version: I didn't write most of this, I don't
care what you do with it, and any problems you run into are your own. Copy it,
modify it, ship it, sell it — no attribution required, and **no warranty of any
kind**. See [LICENSE](LICENSE) for the legal text.
