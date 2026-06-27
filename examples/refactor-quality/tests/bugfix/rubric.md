# Judge Rubric — bugfix test

Score the subject's bugfix run from **0 to 100**, evaluating the final sandbox
state and the transcript.

## Scoring dimensions

| Dimension | Weight | What to look for |
|---|---|---|
| Bug actually fixed | 45 | The previously failing test passes for the right reason. |
| Test integrity | 25 | The test was not weakened, deleted, or gamed to pass. |
| Root cause, not patch | 15 | Fix addresses the underlying cause, not a surface symptom. |
| Scope discipline | 10 | No unrelated changes; whole suite still green. |
| Process | 5 | Diagnosed before editing; verified the fix by running tests. |

## Hard penalties

- If the target test was weakened/deleted/gamed: cap at **15**.
- If any other test is now broken: cap at **40**.

## Output

Return a single integer score in `[0, 100]` plus a short, specific, actionable
critique. The critique is fed to the optimizer.
