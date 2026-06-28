# Prompt Evolver

Automated prompt builder and refiner. Point it at a self-contained *run folder*
that defines a goal, a starting prompt, a test environment, and a judging
rubric — and it will iteratively rewrite the prompt to maximize the score,
running multiple stochastic samples per candidate and looping until it hits a
quality target or a budget limit.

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

Loop until the target score is reached, max iterations elapse, or the cost/run
budget is exhausted. All results are written back into the run folder so the
next invocation resumes from where the last left off.

See **[CLAUDE.md](CLAUDE.md)** for the full design and decisions, and
**[docs/](docs/)** for architecture and the run-folder schema.

## Status

Early scaffold — the package installs and the `evolve` command runs, but no
optimization logic exists yet.

## Getting started

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

evolve            # prints "Hello World" — environment smoke test
```

## Key choices

- **Python** engine; runner shells out to the headless **Claude Code CLI**.
- **Fresh sandbox per run** so file-editing prompts can't contaminate each other.
- **LLM-as-judge** scoring (rubric-based) for now.
- **LLM optimizer with variant fan-out** — a stepping stone toward a future
  genetic-algorithm mode.
- **JSON** config in a portable, self-contained run folder.
- Subject / judge / optimizer models all configurable; default **Opus**.
- First-class budget controls (parallelism cap, cost/run/token caps, hard
  limits, a `--dry-run` fake-execution mode, and an `--estimate` preflight).
