"""LLM-as-judge scoring.

Scores a single subject run against a test's rubric. The judge sees the **full
conversation transcript** (everything the subject thought, called, and said) and
the **final folder state** the run left behind — not just the final answer —
then emits a JSON verdict.
"""

import json
import random
import re
from dataclasses import dataclass

from prompt_evolver import dryrun
from prompt_evolver.runner import run_subject

_JUDGE_SYSTEM = """You are a strict evaluation judge. You will be given a rubric, \
the task the assistant was asked to do, the FULL transcript of what the assistant \
did (its reasoning, tool calls, and tool results), and the final state of the \
working folder after the run. Score the run according to the rubric, considering \
everything the assistant did and produced — not just its closing message.

Respond with ONLY a JSON object on a single line, no prose, no code fences:
{"score": <integer in the rubric's scale>, "justification": "<one sentence>"}
Do NOT use double-quote characters inside the justification text; if you need to
quote something, use single quotes."""

_SCORE_RE = re.compile(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)')
_JUSTIFICATION_RE = re.compile(r'"justification"\s*:\s*"(.*)"', re.DOTALL)


@dataclass
class Verdict:
    score: float
    justification: str
    cost_usd: float = 0.0
    tokens: int = 0


def _parse_verdict(text: str) -> tuple[float, str]:
    """Extract (score, justification) from the judge's response, robustly.

    Tries strict JSON first; falls back to regex when the model leaves an
    unescaped quote in the justification (common enough that strict parsing
    alone crashes long runs). The score is required; the justification is
    best-effort.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return float(parsed["score"]), str(parsed.get("justification", ""))
        except (ValueError, KeyError, TypeError):
            pass  # fall through to regex

    score_match = _SCORE_RE.search(text)
    if not score_match:
        raise ValueError(f"no score found in judge output: {text!r}")
    just_match = _JUSTIFICATION_RE.search(text)
    justification = just_match.group(1).strip().rstrip('"}') if just_match else ""
    return float(score_match.group(1)), justification


def _render_folder_state(folder_state: dict[str, str]) -> str:
    if not folder_state:
        return "(no files created or modified)"
    blocks = []
    for path, content in folder_state.items():
        blocks.append(f"### {path}\n```\n{content}\n```")
    return "\n\n".join(blocks)


def judge_run(
    task_prompt: str,
    rubric_text: str,
    scale: list[int],
    model: str,
    transcript: str,
    folder_state: dict[str, str],
    output: str = "",
    timeout_sec: int = 120,
) -> Verdict:
    """Score one subject run (transcript + folder state) against the rubric."""
    if dryrun.enabled():
        dryrun.sleep()
        return Verdict(
            score=float(random.randint(int(scale[0]), int(scale[1]))),
            justification="[dry-run] placeholder verdict",
            cost_usd=dryrun.fake_cost(),
            tokens=dryrun.fake_tokens(),
        )

    user = (
        f"# Rubric\n{rubric_text}\n\n"
        f"# Scale\nScore on an integer scale from {scale[0]} to {scale[1]}.\n\n"
        f"# Task given to the assistant\n{task_prompt}\n\n"
        f"# Full transcript of the assistant's run\n{transcript}\n\n"
        f"# Assistant's final answer\n{output}\n\n"
        f"# Final folder state after the run\n{_render_folder_state(folder_state)}"
    )

    result = run_subject(
        task_prompt=user,
        system_prompt=_JUDGE_SYSTEM,
        model=model,
        timeout_sec=timeout_sec,
    )
    if result.is_error:
        raise RuntimeError(f"judge run failed: {result.output}")

    score, justification = _parse_verdict(result.output)
    return Verdict(
        score=score, justification=justification,
        cost_usd=result.cost_usd, tokens=result.tokens,
    )


# Scorer seam: the loop resolves a scorer by the test's `judge.type` rather than
# hardcoding the LLM judge, so a programmatic or hybrid scorer is additive —
# register it here and reference it from a test config. All scorers return a
# Verdict.
SCORERS = {"llm": judge_run}


def get_scorer(judge_type: str):
    """Return the scorer callable for a test's `judge.type` (validated upstream)."""
    try:
        return SCORERS[judge_type]
    except KeyError:
        raise ValueError(f"no scorer registered for judge.type {judge_type!r}") from None
