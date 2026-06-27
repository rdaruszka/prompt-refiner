# Goal

Optimize the **system prompt** used by a Claude Code subject so that it produces
high-quality work reliably across a range of coding tasks.

This experiment scores each candidate prompt against multiple tests (see
`tests/`): a **refactor** task and a **bugfix** task. A good prompt should
generalize — performing well on both, not overfitting to one.

Across tasks, a successful prompt should steer the subject to:

- Understand the task and the existing code before editing.
- Make focused, well-reasoned changes; avoid scope creep and gratuitous churn.
- **Preserve correctness** — keep the test suite green, fix root causes rather
  than symptoms, and never weaken or game tests to pass.
- Verify its own work (run tests) instead of guessing.

The prompt is good only if it achieves these outcomes **consistently across
multiple stochastic runs** of every test, not just occasionally.
