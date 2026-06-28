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
    name: str
    subject_model: str
    judge_model: str
    optimizer_model: str
    artifact_path: Path
    target_type: str
    goal_path: Path
    fitness_aggregate: str
    variants_per_round: int
    refiner_strategy: str
    refiner_timeout_sec: int
    target_fitness: float
    max_iterations: int
    max_cost_usd: float | None
    max_total_runs: int | None
    max_parallel_runs: int

    @property
    def artifact_text(self) -> str:
        return self.artifact_path.read_text()

    @property
    def goal_text(self) -> str:
        return self.goal_path.read_text()


@dataclass
class Test:
    """A single test's evaluation config."""

    name: str
    folder: Path
    weight: float
    task_prompt: str
    seed: str
    timeout_sec: int
    permission_mode: str | None
    subject_model: str | None
    sample_count: int
    sample_aggregate: str
    judge_model: str | None
    rubric_text: str
    scale: list[int]


def load_experiment(folder: Path) -> Experiment:
    """Load the experiment `config.json` from a run folder."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    models = cfg.get("models", {})
    refiner = cfg.get("refiner", {})
    stop = cfg.get("stop", {})
    budget = cfg.get("budget", {})
    return Experiment(
        folder=folder,
        name=cfg.get("name", folder.name),
        subject_model=models.get("subject", "claude-opus-4-8"),
        judge_model=models.get("judge", "claude-opus-4-8"),
        optimizer_model=models.get("optimizer", "claude-opus-4-8"),
        artifact_path=folder / cfg["target"]["path"],
        target_type=cfg["target"].get("type", "system_prompt"),
        goal_path=folder / cfg.get("goal", "goal.md"),
        fitness_aggregate=cfg.get("fitness", {}).get("aggregate", "weighted_mean"),
        variants_per_round=int(refiner.get("variants_per_round", 4)),
        refiner_strategy=refiner.get("strategy", "feedback_hillclimb"),
        # Refining a large artifact into several full variants is slow; default
        # generous and let the experiment override.
        refiner_timeout_sec=int(refiner.get("timeout_sec", 600)),
        target_fitness=float(stop.get("target_fitness", 100.0)),
        # Hard cap on generations — defaults so the loop can never run unbounded.
        max_iterations=int(stop.get("max_iterations", 10)),
        max_cost_usd=budget.get("max_cost_usd"),
        max_total_runs=budget.get("max_total_runs"),
        # How many candidate evaluations run at once. Defaults to 1 (sequential)
        # so parallelism is opt-in per experiment.
        max_parallel_runs=int(budget.get("max_parallel_runs", 1)),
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
        weight=float(cfg.get("weight", 1.0)),
        task_prompt=run["task_prompt"],
        seed=run.get("seed", "seed/"),
        timeout_sec=int(run.get("timeout_sec", 120)),
        permission_mode=run.get("permission_mode"),
        subject_model=run.get("subject_model"),
        sample_count=int(samples.get("count", 1)),
        sample_aggregate=samples.get("aggregate", "mean_variance"),
        judge_model=judge.get("model"),
        rubric_text=rubric_text,
        scale=judge.get("scale", [0, 100]),
    )


def all_test_names(folder: Path) -> list[str]:
    """Return every test subfolder name (alphabetical). A candidate runs all."""
    tests_dir = Path(folder) / "tests"
    names = sorted(p.name for p in tests_dir.iterdir() if (p / "config.json").exists())
    if not names:
        raise FileNotFoundError(f"no tests found under {tests_dir}")
    return names


def first_test_name(folder: Path) -> str:
    """Return the name of the first test subfolder (alphabetical)."""
    return all_test_names(folder)[0]
