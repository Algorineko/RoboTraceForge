"""Allocate experiment, benchmark task, and episode directories."""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from uuid import uuid4


def write_json(path: Path, payload: dict) -> None:
    """Publish a complete UTF-8 record, including when updating a turn with a receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".record-", suffix=".tmp",
                                         mode="w", encoding="utf-8", newline="\n", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _group(directory: Path, meta_name: str, metadata: dict) -> None:
    """Publish metadata before other collectors can see a new run or task."""
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".alloc-") as tmp:
            ready = Path(tmp) / "new"
            write_json(ready / meta_name, metadata)
            try:
                ready.rename(directory)
                return
            except OSError:
                if not directory.is_dir():
                    raise
    marker = directory / meta_name
    if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"existing {directory.name} is not a matching collection {meta_name}")


def allocate_episode(runs_root: Path, task_id: str, init_id: int, run_id: str | None = None) -> Path:
    """Create a fresh attempt, also when two people select the same run/task/seed."""
    now = datetime.now(timezone.utc)
    if run_id is None:
        run_id = f"teacher_live_{now:%Y%m%dT%H%M%S%fZ}_{uuid4().hex[:8]}"
    if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id)
            or run_id.endswith(".") or PureWindowsPath(run_id).is_reserved()):
        raise ValueError("run_id must be a portable directory name of 1 to 96 letters, digits, underscores, dots or hyphens")
    task = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]*)/(0|[1-9][0-9]*)", task_id)
    if not task or PureWindowsPath(task[1]).is_reserved():
        raise ValueError("task_id must have the form suite/task_number")
    if type(init_id) is not int or init_id < 0:
        raise ValueError("init_id must be a nonnegative integer")
    root = Path(runs_root).resolve()
    run = root / run_id
    task_dir = run / "tasks" / task[1] / f"task_{int(task[2]):02d}"
    episodes = task_dir / "episodes"
    if not episodes.resolve().is_relative_to(root):
        raise ValueError("episode directory is outside the collection root")
    _group(run, "run.json", {"schema_version": 1, "run_id": run_id})
    _group(task_dir, "task.json", {"schema_version": 1, "task_id": task_id})
    episode_id = f"seed_{init_id:03d}_{uuid4().hex}"
    directory = episodes / episode_id
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "episode.json", {"schema_version": 1, "run_id": run_id, "task_id": task_id,
               "episode_id": episode_id, "init_id": init_id, "created_at": now.isoformat()})
    return directory
