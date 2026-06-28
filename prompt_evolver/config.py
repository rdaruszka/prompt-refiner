"""Run-folder config loading and validation.

Loads the experiment config (orchestration: models, target, refiner,
population, stop, budget) and every test config (evaluation: run, samples,
judge), resolves referenced files, and applies defaults. Validation is
**fail-loud and up-front**: a misconfigured run folder raises `ConfigError`
before any paid run is launched, never deep inside the loop.
"""

import json
from dataclasses import dataclass
from pathlib import Path

# Known enum-like values, validated at load so a typo fails loud, not silently.
SAMPLE_AGGREGATES = frozenset({"mean_variance", "pass_rate"})
FITNESS_AGGREGATES = frozenset({"weighted_mean", "mean", "min"})
TARGET_TYPES = frozenset(
    {"system_prompt", "user_prompt", "claude_md", "skill", "slash_command",
     "subagent", "file"}
)
RUN_TYPES = frozenset({"claude_code_cli"})
JUDGE_TYPES = frozenset({"llm"})


class ConfigError(ValueError):
    """A run folder's config is missing or invalid. Raised before any run."""


@dataclass
class Experiment:
    """Experiment-level orchestration config."""

    folder: Path
    name: str
    subject_model: str
    judge_model: str
    optimizer_model: str
    artifact_path: Path
    target_type: str
    target_id: str
    target_dest: str | None
    goal_path: Path
    fitness_aggregate: str
    variants_per_round: int
    survivors_per_round: int
    population_size: int
    refiner_strategy: str
    refiner_timeout_sec: int
    target_fitness: float
    max_iterations: int
    max_cost_usd: float | None
    max_total_runs: int | None
    max_total_tokens: int | None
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
    run_type: str
    timeout_sec: int
    permission_mode: str | None
    subject_model: str | None
    sample_count: int
    sample_aggregate: str
    pass_threshold: float | None
    judge_type: str
    judge_model: str | None
    rubric_text: str
    scale: list[int]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


# Suffixes that mark a one-line rubric value as a file reference, not inline text.
_RUBRIC_FILE_SUFFIXES = (".md", ".markdown", ".txt", ".rst")


def _resolve_rubric(test_dir: Path, rubric: str, cfg_path: Path) -> str:
    """Resolve a `judge.rubric` value to its text.

    Inline when it starts with '#' (markdown) or spans multiple lines;
    otherwise a single-line value is treated as a path to a rubric file under
    the test dir. A value that clearly names a file (a text suffix or a '/')
    but does not exist is a hard error — fail loud here rather than silently
    use the literal filename as the rubric and waste a paid run on it.
    """
    stripped = rubric.strip()
    if stripped.startswith("#") or "\n" in stripped:
        return rubric
    path = test_dir / stripped
    if path.exists():
        return path.read_text()
    if stripped.endswith(_RUBRIC_FILE_SUFFIXES) or "/" in stripped:
        raise ConfigError(f"{cfg_path}: judge.rubric file not found: {path}")
    return rubric  # short single-line inline rubric


def load_experiment(folder: Path) -> Experiment:
    """Load and validate the experiment `config.json` from a run folder."""
    folder = Path(folder)
    cfg_path = folder / "config.json"
    _require(cfg_path.exists(), f"missing experiment config: {cfg_path}")
    try:
        cfg = json.loads(cfg_path.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {cfg_path}: {exc}") from exc

    _require("target" in cfg, f"{cfg_path}: missing required 'target'")
    target = cfg["target"]
    _require("path" in target, f"{cfg_path}: target.path is required")

    models = cfg.get("models", {})
    refiner = cfg.get("refiner", {})
    population = cfg.get("population", {})
    stop = cfg.get("stop", {})
    budget = cfg.get("budget", {})
    fitness = cfg.get("fitness", {})

    artifact_path = folder / target["path"]
    goal_path = folder / cfg.get("goal", "goal.md")
    target_type = target.get("type", "system_prompt")
    fitness_aggregate = fitness.get("aggregate", "weighted_mean")

    _require(artifact_path.exists(), f"target artifact not found: {artifact_path}")
    _require(goal_path.exists(), f"goal file not found: {goal_path}")
    _require(
        target_type in TARGET_TYPES,
        f"{cfg_path}: unknown target.type {target_type!r}; "
        f"expected one of {sorted(TARGET_TYPES)}",
    )
    _require(
        fitness_aggregate in FITNESS_AGGREGATES,
        f"{cfg_path}: unknown fitness.aggregate {fitness_aggregate!r}; "
        f"expected one of {sorted(FITNESS_AGGREGATES)}",
    )

    variants = int(refiner.get("variants_per_round", 4))
    survivors = int(refiner.get("survivors_per_round", 1))
    pop_size = int(population.get("size", 1))
    max_iters = int(stop.get("max_iterations", 10))
    parallel = int(budget.get("max_parallel_runs", 1))

    _require(variants >= 1, f"{cfg_path}: refiner.variants_per_round must be >= 1")
    _require(survivors >= 1, f"{cfg_path}: refiner.survivors_per_round must be >= 1")
    _require(pop_size >= 1, f"{cfg_path}: population.size must be >= 1")
    _require(max_iters >= 0, f"{cfg_path}: stop.max_iterations must be >= 0")
    _require(parallel >= 1, f"{cfg_path}: budget.max_parallel_runs must be >= 1")

    def _opt_number(key: str, cast):
        """Coerce an optional budget number, failing loud on a bad value."""
        val = budget.get(key)
        if val is None:
            return None
        try:
            val = cast(val)
        except (TypeError, ValueError):
            raise ConfigError(f"{cfg_path}: budget.{key} must be a number") from None
        _require(val > 0, f"{cfg_path}: budget.{key} must be > 0 if set")
        return val

    max_cost_usd = _opt_number("max_cost_usd", float)
    max_total_runs = _opt_number("max_total_runs", int)
    max_total_tokens = _opt_number("max_total_tokens", int)

    return Experiment(
        folder=folder,
        name=cfg.get("name", folder.name),
        subject_model=models.get("subject", "claude-opus-4-8"),
        judge_model=models.get("judge", "claude-opus-4-8"),
        optimizer_model=models.get("optimizer", "claude-opus-4-8"),
        artifact_path=artifact_path,
        target_type=target_type,
        target_id=target.get("id", "artifact"),
        target_dest=target.get("dest"),
        goal_path=goal_path,
        fitness_aggregate=fitness_aggregate,
        variants_per_round=variants,
        survivors_per_round=survivors,
        population_size=pop_size,
        refiner_strategy=refiner.get("strategy", "feedback_hillclimb"),
        # Refining a large artifact into several full variants is slow; default
        # generous and let the experiment override.
        refiner_timeout_sec=int(refiner.get("timeout_sec", 600)),
        target_fitness=float(stop.get("target_fitness", 100.0)),
        # Hard cap on generations — defaults so the loop can never run unbounded.
        max_iterations=max_iters,
        max_cost_usd=max_cost_usd,
        max_total_runs=max_total_runs,
        max_total_tokens=max_total_tokens,
        # How many candidate evaluations run at once. Defaults to 1 (sequential)
        # so parallelism is opt-in per experiment.
        max_parallel_runs=parallel,
    )


def load_test(folder: Path, name: str) -> Test:
    """Load and validate a single test config from `tests/<name>/`."""
    test_dir = Path(folder) / "tests" / name
    cfg_path = test_dir / "config.json"
    _require(cfg_path.exists(), f"missing test config: {cfg_path}")
    try:
        cfg = json.loads(cfg_path.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {cfg_path}: {exc}") from exc

    run = cfg.get("run", {})
    samples = cfg.get("samples", {})
    judge = cfg.get("judge", {})

    _require("task_prompt" in run, f"{cfg_path}: run.task_prompt is required")

    run_type = run.get("type", "claude_code_cli")
    _require(
        run_type in RUN_TYPES,
        f"{cfg_path}: unknown run.type {run_type!r}; expected one of {sorted(RUN_TYPES)}",
    )

    seed = run.get("seed", "seed/")
    seed_dir = test_dir / seed
    _require(seed_dir.exists(), f"{cfg_path}: seed dir not found: {seed_dir}")

    sample_count = int(samples.get("count", 1))
    _require(sample_count >= 1, f"{cfg_path}: samples.count must be >= 1")

    sample_aggregate = samples.get("aggregate", "mean_variance")
    _require(
        sample_aggregate in SAMPLE_AGGREGATES,
        f"{cfg_path}: unknown samples.aggregate {sample_aggregate!r}; "
        f"expected one of {sorted(SAMPLE_AGGREGATES)}",
    )

    pass_threshold = samples.get("pass_threshold")
    if sample_aggregate == "pass_rate":
        _require(
            pass_threshold is not None,
            f"{cfg_path}: samples.pass_threshold is required when aggregate is 'pass_rate'",
        )

    scale = judge.get("scale", [0, 100])
    _require(
        isinstance(scale, list) and len(scale) == 2 and scale[0] < scale[1],
        f"{cfg_path}: judge.scale must be [min, max] with min < max",
    )

    judge_type = judge.get("type", "llm")
    _require(
        judge_type in JUDGE_TYPES,
        f"{cfg_path}: unknown judge.type {judge_type!r}; expected one of {sorted(JUDGE_TYPES)}",
    )

    rubric = judge.get("rubric", "")
    _require(bool(rubric), f"{cfg_path}: judge.rubric is required")
    rubric_text = _resolve_rubric(test_dir, rubric, cfg_path)

    return Test(
        name=cfg.get("name", name),
        folder=test_dir,
        weight=float(cfg.get("weight", 1.0)),
        task_prompt=run["task_prompt"],
        seed=seed,
        run_type=run_type,
        timeout_sec=int(run.get("timeout_sec", 120)),
        permission_mode=run.get("permission_mode"),
        subject_model=run.get("subject_model"),
        sample_count=sample_count,
        sample_aggregate=sample_aggregate,
        pass_threshold=None if pass_threshold is None else float(pass_threshold),
        judge_type=judge_type,
        judge_model=judge.get("model"),
        rubric_text=rubric_text,
        scale=scale,
    )


def all_test_names(folder: Path) -> list[str]:
    """Return every test subfolder name (alphabetical). A candidate runs all."""
    tests_dir = Path(folder) / "tests"
    _require(tests_dir.is_dir(), f"no tests/ directory in run folder: {tests_dir}")
    names = sorted(p.name for p in tests_dir.iterdir() if (p / "config.json").exists())
    _require(bool(names), f"no tests found under {tests_dir}")
    return names


def load_run_folder(folder: Path) -> tuple[Experiment, list[Test]]:
    """Load + validate the whole run folder. Raises ConfigError on any problem."""
    folder = Path(folder)
    _require(folder.is_dir(), f"run folder does not exist: {folder}")
    experiment = load_experiment(folder)
    tests = [load_test(folder, name) for name in all_test_names(folder)]
    return experiment, tests
