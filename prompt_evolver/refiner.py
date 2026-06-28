"""LLM refiner.

Produces N improved, *distinct* variants of an artifact from the goal + judge
feedback, in a single optimizer session.

Rather than have the optimizer regenerate the full artifact N times (mostly
wasted output tokens, and slow for a large artifact), we pre-duplicate the
current artifact into N files in a scratch workspace and have the optimizer
**edit each copy in place**. With file-editing tools it emits targeted diffs, not
whole documents — far cheaper and faster — and we read the edited files back as
the variants. One session (not N) keeps the variants diverse: the optimizer sees
all N at once and is told to make them meaningfully different.
"""

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from prompt_evolver import dryrun
from prompt_evolver.runner import run_subject

_TASK = """The folder you are in contains {n} identical copies of an instruction \
artifact, named:
{file_list}

Each file is a copy of the CURRENT artifact. Your job is to EDIT EACH FILE IN \
PLACE so that each becomes a distinct, improved version of the artifact.

# Goal the artifact should achieve
{goal}

# Feedback on the current artifact (from judges who scored it)
{feedback}

# Requirements
- Edit the {n} files directly with your file-editing tools. Make targeted edits \
that keep what already works — do NOT rewrite a file wholesale unless a section \
genuinely needs replacing. The point is efficient, surgical improvement.
- The {n} variants must be MEANINGFULLY DIFFERENT from each other: distinct \
strategies for achieving the goal and addressing the feedback, not the same edit \
repeated. Treat them as competing hypotheses to test against each other.
- Each file must remain a complete, valid, ready-to-use artifact.
- Only edit the {n} files listed above. Do not create or delete files.

When finished, briefly note the distinct approach each variant took."""


@dataclass
class RefineResult:
    variants: list[str]
    cost_usd: float
    raw: str
    tokens: int = 0


def refine(
    goal: str,
    artifact_text: str,
    feedback: str,
    n: int,
    model: str,
    run_folder: Path,
    suffix: str = ".md",
    timeout_sec: int = 600,
) -> RefineResult:
    """Produce up to `n` distinct improved variants by editing copies in place."""
    if dryrun.enabled():
        dryrun.sleep()
        return RefineResult(
            variants=[f"[dry-run] placeholder variant {i} of the artifact" for i in range(1, n + 1)],
            cost_usd=dryrun.fake_cost(),
            raw="[dry-run]",
            tokens=dryrun.fake_tokens(),
        )

    workspace = Path(run_folder) / "runs" / f"refine-{uuid.uuid4().hex}"
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        names = [f"variant-{i}{suffix}" for i in range(1, n + 1)]
        for name in names:
            (workspace / name).write_text(artifact_text)

        task = _TASK.format(
            n=n,
            file_list="\n".join(f"- {name}" for name in names),
            goal=goal,
            feedback=feedback,
        )
        result = run_subject(
            task_prompt=task,
            system_prompt=None,            # keep the full agent + its editing tools
            model=model,
            cwd=workspace,
            permission_mode="bypassPermissions",
            timeout_sec=timeout_sec,
        )
        if result.is_error:
            raise RuntimeError(f"refiner run failed: {result.output}")

        variants = [(workspace / name).read_text() for name in names if (workspace / name).exists()]
        if not variants:
            raise ValueError("refiner left no variant files to read back")

        return RefineResult(
            variants=variants, cost_usd=result.cost_usd,
            raw=result.output, tokens=result.tokens,
        )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
