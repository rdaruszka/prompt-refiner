"""Run-folder config loading.

Minimal loader for the pieces needed to run a single test: the experiment
config (models + target artifact) and one test config (task, samples, judge).
Validation is intentionally light for now.
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Experiment:
    """Experiment-level orchestration config (subset we currently use)."""

    folder: Path
    subject_model: str
    judge_model: str
    artifact_path: Path

    @property
    def artifact_text(self) -> str:
        return self.artifact_path.read_text()


@dataclass
class Test:
    """A single test's evaluation config."""

    name: str
    folder: Path
    task_prompt: str
    seed: str
    timeout_sec: int
    permission_mode: str | None
    subject_model: str | None
    sample_count: int
    judge_model: str | None
    rubric_text: str
    scale: list[int]


def load_experiment(folder: Path) -> Experiment:
    """Load the experiment `config.json` from a run folder."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    models = cfg.get("models", {})
    return Experiment(
        folder=folder,
        subject_model=models.get("subject", "claude-opus-4-8"),
        judge_model=models.get("judge", "claude-opus-4-8"),
        artifact_path=folder / cfg["target"]["path"],
    )


def load_test(folder: Path, name: str) -> Test:
    """Load a single test config from `tests/<name>/` in the run folder."""
    test_dir = Path(folder) / "tests" / name
    cfg = json.loads((test_dir / "config.json").read_text())
    run = cfg.get("run", {})
    samples = cfg.get("samples", {})
    judge = cfg.get("judge", {})

    rubric = judge.get("rubric", "")
    rubric_text = rubric
    if rubric and not rubric.strip().startswith("#") and (test_dir / rubric).exists():
        rubric_text = (test_dir / rubric).read_text()

    return Test(
        name=cfg.get("name", name),
        folder=test_dir,
        task_prompt=run["task_prompt"],
        seed=run.get("seed", "seed/"),
        timeout_sec=int(run.get("timeout_sec", 120)),
        permission_mode=run.get("permission_mode"),
        subject_model=run.get("subject_model"),
        sample_count=int(samples.get("count", 1)),
        judge_model=judge.get("model"),
        rubric_text=rubric_text,
        scale=judge.get("scale", [0, 100]),
    )


def first_test_name(folder: Path) -> str:
    """Return the name of the first test subfolder (alphabetical)."""
    tests_dir = Path(folder) / "tests"
    names = sorted(p.name for p in tests_dir.iterdir() if (p / "config.json").exists())
    if not names:
        raise FileNotFoundError(f"no tests found under {tests_dir}")
    return names[0]
