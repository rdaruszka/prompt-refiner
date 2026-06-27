"""Results persistence.

Writes a durable record of each run+judge into the run folder's `results/`
directory so any past result is reproducible. For now this stores individual
runs under `results/runs/<id>.json`; once the optimization loop lands, records
will be grouped per candidate/generation (see docs/RUN_FOLDER.md).
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def new_run_id() -> str:
    """A sortable, unique id: `<UTC-timestamp>-<short-uuid>`."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def store_run_result(run_folder: Path, record: dict) -> Path:
    """Persist one lean run+judge record as JSON; returns the file path.

    Keep this small and queryable — score, justification, costs, and the inputs
    that identify the run. Bulky transcript/output/folder dumps are written
    separately via `store_transcript`, not inlined here.
    """
    runs_dir = Path(run_folder) / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{record['id']}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def store_transcript(run_folder: Path, run_id: str, text: str) -> Path:
    """Write the full transcript/output/folder dump as an opt-in sidecar file."""
    runs_dir = Path(run_folder) / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{run_id}.transcript.txt"
    path.write_text(text)
    return path
