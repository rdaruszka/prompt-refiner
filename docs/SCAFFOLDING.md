# Scaffolding a run folder with Claude Code

A [run folder](RUN_FOLDER.md) is just files — `config.json`, a `goal.md`, a seed
artifact, and one or more `tests/<name>/` directories with their own config,
rubric, and seed fixture. You can write all of that by hand, but the fastest way
to stand up a new experiment is to let **Claude Code** scaffold it for you and
then review what it produced.

This guide assumes you have the [Claude Code
CLI](https://docs.anthropic.com/en/docs/claude-code) installed and are running it
from the root of this repository (so it can read [docs/RUN_FOLDER.md](RUN_FOLDER.md)
and the [example](../examples/refactor-quality) for reference).

## The idea

You bring three things; Claude Code turns them into a valid run folder:

1. **What you're optimizing** — the artifact type (`system_prompt`, `claude_md`,
   `slash_command`, `subagent`, `skill`, `user_prompt`, or a plain `file`) and a
   seed version of it (even a rough first draft).
2. **What "good" means** — the outcomes you want, in plain language. This becomes
   `goal.md` and the per-test rubrics.
3. **How to test it** — one or more representative tasks the prompt should handle
   well, each with a starting fixture (the files copied into the sandbox).

Claude Code knows the schema (point it at [RUN_FOLDER.md](RUN_FOLDER.md)) and can
generate the JSON, the rubrics, and the seed fixtures, then sanity-check them.

## A starting prompt

Open Claude Code in this repo and give it something like:

```
Read docs/RUN_FOLDER.md and examples/refactor-quality, then scaffold a new run
folder at ./experiments/<name>.

I want to optimize a <ARTIFACT TYPE> whose job is <ONE-LINE DESCRIPTION>. My
current draft is below (or at <PATH>):

<PASTE THE SEED ARTIFACT>

It should be tested against these tasks:
  1. <TASK ONE> — starting from <DESCRIBE THE FIXTURE FILES>
  2. <TASK TWO> — ...

"Good" means: <BULLET THE OUTCOMES YOU CARE ABOUT — correctness, no scope creep,
verifies its own work, etc.>

Produce: config.json, goal.md, artifacts/, and a tests/<name>/ folder per task
(each with config.json, rubric.md, and a seed/ fixture). Keep budgets
conservative for a first run.
```

Fill in the angle-bracket parts. The more concrete you are about the tasks and
the rubric, the less you'll have to fix afterward.

## What to check before spending money

Claude Code can produce a folder that *looks* right but encodes choices you'd
want to change. Review these before launching a real (non-`--dry-run`) loop:

- **The rubrics.** This is where most of the quality lives. Make sure each
  `rubric.md` actually rewards the outcomes in your goal and can't be gamed
  (e.g. "tests pass" should mean *the original* tests, not weakened ones).
- **The seed fixtures.** Each `tests/<name>/seed/` should contain a realistic
  starting state and, where relevant, a test suite the subject must keep green.
- **`samples.count`.** More samples = stabler scores but linearly more cost.
- **Budgets.** Confirm `budget` caps (`max_cost_usd`, `max_total_runs`,
  `max_total_tokens`) and `stop.max_iterations` are sane for a first run.
- **The target injection.** Check `target.type` matches what you're tuning (e.g.
  `slash_command` lands at `.claude/commands/<id>.md` in the sandbox).

Then dry-run the plumbing to exercise the loop without spending tokens:

```sh
evolve ./experiments/<name> --dry-run        # exercise the loop end to end, free
```

When the dry run looks reasonable, drop the flag and run it for real. See the
[README](../README.md#usage) for the full flag set and
[RUN_FOLDER.md](RUN_FOLDER.md) for every config field.

## Iterating

A run folder is portable and self-contained, so it's easy to evolve the
experiment itself: ask Claude Code to add another test, tighten a rubric, or
swap the artifact type, then re-run it. Because results live in
`results/state.json`, a fresh run **resumes** from the last checkpoint — pass
`--fresh` when a config change means you want to start the search over.
