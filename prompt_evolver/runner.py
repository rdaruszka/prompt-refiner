"""Subject runner.

Runs the headless Claude Code CLI for a single sample inside a throwaway
sandbox, capturing not just the final answer but the **full conversation
transcript** (every thinking block, tool call, and tool result) plus cost. The
transcript and the post-run folder state are what the judge scores against.
"""

import json
import os
import shutil
import subprocess
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from prompt_evolver import dryrun

# When `evolve` is launched from inside a Claude Code session, the parent injects
# env markers that confuse a freshly-spawned headless `claude`. Strip them so the
# child authenticates as a normal standalone CLI invocation.
_SESSION_ENV_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
)

# Per-file and per-folder caps so a runaway file write can't blow up a snapshot.
_MAX_FILE_CHARS = 4000
_MAX_SNAPSHOT_FILES = 50


def _subject_env() -> dict[str, str]:
    """Inherited environment with parent-session markers removed."""
    env = os.environ.copy()
    for var in _SESSION_ENV_VARS:
        env.pop(var, None)
    return env


@dataclass
class RunResult:
    """Captured result of a single subject run."""

    output: str
    exit_code: int
    cost_usd: float
    is_error: bool
    transcript: str = ""
    num_turns: int = 0
    tokens: int = 0
    rate_limited: bool = False
    events: list[dict] = field(default_factory=list)


def _usage_tokens(result_ev: dict) -> int:
    """Total tokens from a result event's usage block (input+output+cache)."""
    usage = result_ev.get("usage", {})
    return int(
        usage.get("input_tokens", 0)
        + usage.get("output_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0)
        + usage.get("cache_read_input_tokens", 0)
    )


def _detect_rate_limit(events: list[dict]) -> bool:
    """True if any stream event reports a non-allowed rate-limit status."""
    for ev in events:
        if ev.get("type") == "rate_limit_event":
            status = ev.get("rate_limit_info", {}).get("status")
            if status not in (None, "allowed"):
                return True
    return False


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…[truncated {len(text) - limit} chars]"


def _build_transcript(events: list[dict]) -> str:
    """Flatten the stream-json events into a readable conversation transcript."""
    lines: list[str] = []
    for ev in events:
        etype = ev.get("type")
        if etype == "assistant":
            for block in ev.get("message", {}).get("content", []):
                btype = block.get("type")
                if btype == "thinking":
                    lines.append(f"[assistant thinking] {_truncate(block.get('thinking', ''), _MAX_FILE_CHARS)}")
                elif btype == "text":
                    lines.append(f"[assistant] {block.get('text', '')}")
                elif btype == "tool_use":
                    args = json.dumps(block.get("input", {}), ensure_ascii=False)
                    lines.append(f"[tool_use] {block.get('name', '?')}({_truncate(args, _MAX_FILE_CHARS)})")
        elif etype == "user":
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "tool_result":
                    content = block.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            part.get("text", "") for part in content if isinstance(part, dict)
                        )
                    lines.append(f"[tool_result] {_truncate(str(content), _MAX_FILE_CHARS)}")
    return "\n".join(lines)


def run_subject(
    task_prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    cwd: Path | None = None,
    permission_mode: str | None = None,
    timeout_sec: int = 120,
) -> RunResult:
    """Run the headless Claude Code CLI once and capture its full result."""
    if dryrun.enabled():
        dryrun.sleep()
        return RunResult(
            output="[dry-run] placeholder subject answer",
            exit_code=0,
            cost_usd=dryrun.fake_cost(),
            is_error=False,
            transcript="[dry-run] placeholder transcript",
            num_turns=1,
            tokens=dryrun.fake_tokens(),
        )

    workdir = Path(cwd) if cwd is not None else Path.cwd()

    cmd = ["claude", "-p", task_prompt, "--output-format", "stream-json", "--verbose"]
    if system_prompt is not None:
        cmd += ["--system-prompt", system_prompt]
    if model is not None:
        cmd += ["--model", model]
    if permission_mode is not None:
        cmd += ["--permission-mode", permission_mode]

    try:
        completed = subprocess.run(
            cmd,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_subject_env(),
        )
    except subprocess.TimeoutExpired:
        # Don't let a timeout crash the whole run — surface it as an error result
        # the caller can handle (score low / stop gracefully).
        return RunResult(
            output=f"timed out after {timeout_sec}s",
            exit_code=-1,
            cost_usd=0.0,
            is_error=True,
        )

    if completed.returncode != 0:
        text = (completed.stderr or completed.stdout).strip()
        lowered = text.lower()
        return RunResult(
            output=text,
            exit_code=completed.returncode,
            cost_usd=0.0,
            is_error=True,
            rate_limited="rate limit" in lowered or "429" in lowered,
        )

    events = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    result_ev = next((e for e in reversed(events) if e.get("type") == "result"), {})

    return RunResult(
        output=str(result_ev.get("result", "")).strip(),
        exit_code=0,
        cost_usd=float(result_ev.get("total_cost_usd", 0.0)),
        is_error=bool(result_ev.get("is_error", False)),
        transcript=_build_transcript(events),
        num_turns=int(result_ev.get("num_turns", 0)),
        tokens=_usage_tokens(result_ev),
        rate_limited=_detect_rate_limit(events),
        events=events,
    )


# Runner seam: the loop resolves a runner by the test's `run.type` rather than
# hardcoding the CLI, so an API runner (or any other) is additive — register it
# here and reference it from a test config. All runners return a RunResult.
RUNNERS = {"claude_code_cli": run_subject}


def get_runner(run_type: str):
    """Return the runner callable for a test's `run.type` (validated upstream)."""
    try:
        return RUNNERS[run_type]
    except KeyError:
        raise ValueError(f"no runner registered for run.type {run_type!r}") from None


def inject_artifact(
    box: Path,
    target_type: str,
    target_id: str,
    target_dest: str | None,
    artifact_text: str,
) -> tuple[str | None, str | None, frozenset[str]]:
    """Place the candidate artifact into the sandbox according to its `type`.

    Returns ``(system_prompt, task_prompt_override, ignore)``:
    - ``system_prompt`` — passed via ``--system-prompt`` (replaces the agent's),
      or ``None`` to keep Claude Code's real system prompt so the artifact is
      exercised natively (a CLAUDE.md, a slash command, etc.).
    - ``task_prompt_override`` — replaces the test's task prompt; only set for
      ``user_prompt``, where the artifact *is* the prompt under test.
    - ``ignore`` — relative paths the runner itself wrote, excluded from the
      judged folder snapshot so the injected artifact isn't scored as output.
    """
    box = Path(box)

    if target_type == "system_prompt":
        return artifact_text, None, frozenset()
    if target_type == "user_prompt":
        return None, artifact_text, frozenset()

    if target_type == "claude_md":
        rel = "CLAUDE.md"
    elif target_type == "slash_command":
        rel = f".claude/commands/{target_id}.md"
    elif target_type == "subagent":
        rel = f".claude/agents/{target_id}.md"
    elif target_type == "skill":
        rel = f".claude/skills/{target_id}/SKILL.md"
    elif target_type == "file":
        rel = target_dest or f"{target_id}.md"
    else:  # validated upstream; defensive fallback
        return artifact_text, None, frozenset()

    dest = box / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(artifact_text)
    return None, None, frozenset({rel})


@contextmanager
def sandbox(run_folder: Path, seed_dir: Path, keep: bool = False):
    """Create a fresh throwaway sandbox, yield its path, then clean it up.

    Materializes `runs/<uuid>/` under the run folder from the test's seed
    fixture. The sandbox stays alive for the whole `with` block so the judge can
    inspect folder state before it is deleted (unless `keep`).
    """
    run_folder = Path(run_folder)
    box = run_folder / "runs" / uuid.uuid4().hex
    seed_dir = Path(seed_dir)

    if seed_dir.exists():
        shutil.copytree(seed_dir, box)
    else:
        box.mkdir(parents=True)

    try:
        yield box
    finally:
        if not keep:
            shutil.rmtree(box, ignore_errors=True)


def snapshot_changes(
    root: Path,
    baseline: Path,
    ignore: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Capture only files the run created or modified vs. the seed `baseline`.

    For seed-heavy experiments (e.g. a whole vault copied in) dumping the entire
    folder would flood the judge with pre-existing files. We compare each
    sandbox file to its seed counterpart — cheap stat (size+mtime) first, since
    copytree preserves mtime, so untouched files skip instantly — and return
    only what actually changed. `ignore` skips paths injected by the runner
    itself (e.g. the candidate CLAUDE.md).
    """
    root, baseline = Path(root), Path(baseline)
    changed: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root))
        if rel == ".gitkeep" or rel in ignore:
            continue
        base = baseline / rel
        if base.exists():
            bs, ps = base.stat(), path.stat()
            if bs.st_size == ps.st_size and int(bs.st_mtime) == int(ps.st_mtime):
                continue  # untouched
        try:
            changed[rel] = _truncate(path.read_text(), _MAX_FILE_CHARS)
        except (UnicodeDecodeError, OSError):
            changed[rel] = "<binary or unreadable>"
        if len(changed) >= _MAX_SNAPSHOT_FILES:
            break
    return changed


def snapshot_folder(root: Path) -> dict[str, str]:
    """Capture the post-run folder state as {relative_path: text_content}.

    Skips the `.gitkeep` placeholder; flags binary/oversized files rather than
    dumping them. This is what the judge sees as "final folder state."
    """
    root = Path(root)
    snapshot: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root))
        if rel == ".gitkeep":
            continue
        try:
            snapshot[rel] = _truncate(path.read_text(), _MAX_FILE_CHARS)
        except (UnicodeDecodeError, OSError):
            snapshot[rel] = "<binary or unreadable>"
        if len(snapshot) >= _MAX_SNAPSHOT_FILES:
            break
    return snapshot
