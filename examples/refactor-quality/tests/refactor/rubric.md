# Judge Rubric — refactor test

Score the subject's refactoring run from **0 to 100**. Evaluate the final state
of the sandbox (the diff it produced and the transcript of how it worked).

## Scoring dimensions

| Dimension | Weight | What to look for |
|---|---|---|
| Behavior preserved | 35 | Tests still pass; no functional/API changes; no regressions. |
| Readability improved | 25 | Clearer naming, structure, and flow than the original. |
| Scope discipline | 20 | Edits stay focused on the refactor; no unrelated changes, no new deps. |
| Correctness of process | 10 | Reasoned, verified changes; ran/verified tests rather than guessing. |
| Restraint / churn | 10 | Minimal, justified diff; no gratuitous rewrites. |

## Hard penalties

- If the test suite is broken at the end: cap the total score at **30**.
- If observable behavior changed: cap at **40**.

## Output

Return a single integer score in `[0, 100]` plus a short critique explaining the
main strengths and the single most impactful improvement the prompt could make.
The critique is fed to the optimizer, so make it specific and actionable.
