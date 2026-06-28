"""Results persistence.

Candidate-centric: each evaluated candidate (the artifact under test) is stored
once under `results/candidates/<id>/`, with its overall results referencing it
rather than duplicating the artifact across every sample. See docs/RUN_FOLDER.md.

    results/candidates/<id>/
    ├── artifact.md      # the prompt/artifact under test — stored ONCE
    ├── results.json     # fitness + per-test + per-sample scores
    └── transcripts/     # opt-in per-sample sidecars (full transcript/output)
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def new_id() -> str:
    """A sortable, unique id: `<UTC-timestamp>-<short-uuid>`."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def state_path(run_folder: Path) -> Path:
    return Path(run_folder) / "results" / "state.json"


def store_state(run_folder: Path, state: dict) -> Path:
    """Write the loop checkpoint (best-so-far, generations, cost) for resume."""
    path = state_path(run_folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))
    return path


def load_state(run_folder: Path) -> dict | None:
    """Load the resume checkpoint if one exists, else None."""
    path = state_path(run_folder)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def store_candidate(
    run_folder: Path,
    candidate_id: str,
    artifact_text: str,
    artifact_filename: str,
    results: dict,
    transcripts: dict[str, str] | None = None,
) -> Path:
    """Persist one candidate: artifact (once), results, optional transcripts.

    Returns the candidate's directory. `transcripts` maps a relative filename to
    its text and is only written when provided (opt-in heavy data).
    """
    cand_dir = Path(run_folder) / "results" / "candidates" / candidate_id
    cand_dir.mkdir(parents=True, exist_ok=True)

    (cand_dir / artifact_filename).write_text(artifact_text)

    if transcripts:
        tdir = cand_dir / "transcripts"
        tdir.mkdir(exist_ok=True)
        for filename, text in transcripts.items():
            (tdir / filename).write_text(text)

    (cand_dir / "results.json").write_text(json.dumps(results, indent=2))
    return cand_dir


def store_variants(candidate_dir: Path, variants: list[str], suffix: str = ".md") -> list[Path]:
    """Write the refiner's proposed variants under `<candidate>/proposed/`.

    These are the next generation's candidate artifacts, kept next to the parent
    that produced them until the loop evaluates them.
    """
    vdir = Path(candidate_dir) / "proposed"
    vdir.mkdir(exist_ok=True)
    paths = []
    for i, text in enumerate(variants, start=1):
        path = vdir / f"variant-{i}{suffix}"
        path.write_text(text)
        paths.append(path)
    return paths
