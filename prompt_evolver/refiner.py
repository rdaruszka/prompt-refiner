"""LLM refiner.

Given the goal, the current artifact, and the judges' feedback, a SINGLE
optimizer call proposes N improved, *distinct* rewrites of the artifact. One
call (not N independent calls) is deliberate: the optimizer sees all variants it
is producing at once and is told to make them meaningfully different, which
avoids the near-duplicate collapse you get when N blind calls each chase the
same obvious fix.

The optimizer returns each full replacement artifact between marker lines, which
we split back out. Markdown/prose artifacts survive this far more reliably than
being packed into JSON strings.
"""

import re
from dataclasses import dataclass

from prompt_evolver import dryrun
from prompt_evolver.runner import run_subject

_BEGIN = "=====BEGIN VARIANT====="
_END = "=====END VARIANT====="

_VARIANT_RE = re.compile(
    re.escape(_BEGIN) + r"\s*(.*?)\s*" + re.escape(_END),
    re.DOTALL,
)

_SYSTEM = f"""You are a prompt optimizer. You improve an instruction artifact so \
it better achieves a stated goal, using feedback from judges who scored the \
current version.

You will be given the GOAL, the CURRENT ARTIFACT, and FEEDBACK (scores and \
per-sample critiques). Propose several improved rewrites of the artifact.

Hard requirements:
- Each variant must be the COMPLETE replacement artifact, ready to use as-is —
  not a diff, note, or description of changes.
- The variants must be MEANINGFULLY DIFFERENT from each other: distinct
  strategies for achieving the goal, not minor rewordings of one idea. Treat
  them as competing hypotheses you want to test against each other.
- Directly address the critiques in the feedback.

Output format — output ONLY the variants, each wrapped exactly like this with
nothing else between or around them:
{_BEGIN}
<full artifact text for variant 1>
{_END}
{_BEGIN}
<full artifact text for variant 2>
{_END}"""


@dataclass
class RefineResult:
    variants: list[str]
    cost_usd: float
    raw: str


def _parse_variants(text: str) -> list[str]:
    """Pull each marker-wrapped variant out of the optimizer's response."""
    return [m.strip() for m in _VARIANT_RE.findall(text) if m.strip()]


def refine(
    goal: str,
    artifact_text: str,
    feedback: str,
    n: int,
    model: str,
    timeout_sec: int = 240,
) -> RefineResult:
    """Produce up to `n` distinct improved variants of the artifact."""
    if dryrun.enabled():
        dryrun.sleep()
        return RefineResult(
            variants=[f"[dry-run] placeholder variant {i} of the artifact" for i in range(1, n + 1)],
            cost_usd=dryrun.fake_cost(),
            raw="[dry-run]",
        )

    user = (
        f"# Goal\n{goal}\n\n"
        f"# Current artifact\n{artifact_text}\n\n"
        f"# Feedback on the current artifact\n{feedback}\n\n"
        f"# Your task\nProduce exactly {n} distinct, improved variants of the "
        f"artifact, each wrapped in the {_BEGIN} / {_END} markers as instructed."
    )

    result = run_subject(
        task_prompt=user,
        system_prompt=_SYSTEM,
        model=model,
        timeout_sec=timeout_sec,
    )
    if result.is_error:
        raise RuntimeError(f"refiner run failed: {result.output}")

    variants = _parse_variants(result.output)
    if not variants:
        raise ValueError(f"refiner produced no parseable variants:\n{result.output[:500]}")

    return RefineResult(
        variants=variants[:n],
        cost_usd=result.cost_usd,
        raw=result.output,
    )
