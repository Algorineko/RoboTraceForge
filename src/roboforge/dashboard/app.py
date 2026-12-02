"""Read-only observation dashboard for RoboTraceForge (local use).

Serves one static page plus a small JSON API over the repo's own evidence:
runs/ledger.csv, reports/*.json, episode transcripts, logs, and live GPU memory.
Nothing here writes or mutates project state; path handling is restricted to the
repository root. Run: .venv/bin/python -m roboforge.dashboard --port 8765
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, FileResponse

from roboforge.dashboard import ops

REPO = Path(__file__).resolve().parents[3]
STATIC = Path(__file__).resolve().parent / "static"
# Use the same failure classification as the pinned RPent evaluation adapter.
sys.path.append(str(REPO / "third_party" / "AgenticRoboRL" / "rl"))
from adapters.rpent_libero import classify_failure

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
TEXT_EXTS = {".log", ".txt", ".json", ".jsonl", ".md", ".yaml", ".yml", ".csv"}

app = FastAPI(title="RoboTraceForge dashboard", docs_url=None, redoc_url=None)


def _safe_path(rel: str, *, text_ok: bool = True, image_ok: bool = True) -> Path:
    """Resolve rel under REPO; refuse traversal and non-evidence extensions."""
    p = (REPO / rel).resolve()
    if not p.is_relative_to(REPO) or ".git" in p.parts:
        raise HTTPException(400, "path escapes repository")
    if p.suffix.lower() in IMAGE_EXTS and image_ok:
        return p
    if text_ok and p.suffix.lower() in TEXT_EXTS:
        return p
    raise HTTPException(400, f"extension {p.suffix!r} not viewable")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/overview")
def overview():
    out: dict = {"repo": str(REPO)}

    lock = _read_yaml(REPO / "configs/environment.lock.yaml") or {}
    out["budget"] = {
        "gpu_hours_used": lock.get("budget", {}).get("gpu_hours_used", 0),
        "gpu_hours_reserved": lock.get("budget", {}).get("gpu_hours_reserved", 0),
        "gpu_hours_limit": lock.get("budget", {}).get("gpu_hours_limit", 50),
        "api_cny_authorized": lock.get("budget", {}).get("api_cny_authorized", 0),
        "env_status": lock.get("status"),
    }

    api_ledger = _read_json(REPO / "reports/api_ledger.json") or {"records": []}
    spend = sum(r.get("cost_cny", 0.0) for r in api_ledger.get("records", []))
    out["api_spend_cny"] = round(spend, 4)
    out["api_requests"] = len(api_ledger.get("records", []))

    teacher = _read_yaml(REPO / "configs/teacher.yaml") or {}
    out["teacher"] = {k: teacher.get(k) for k in
                      ("model", "status", "paid_inference_enabled", "api_budget_cny",
                       "vision_ok", "tool_calls_native", "checked_at", "served_model")}

    episodes = _scan_episodes()
    out["episodes_total"] = len(episodes)
    out["episodes_solved"] = sum(1 for e in episodes if e["solved"] is True)
    out["episodes_failed"] = sum(1 for e in episodes if e["solved"] is False)

    teacher_check = _read_json(REPO / "reports/teacher_check.json")
    if teacher_check:
        out["teacher_check"] = {
            "ts": teacher_check.get("ts"),
            "critical_ok": teacher_check.get("critical_ok"),
            "spend_cny_total": teacher_check.get("spend_cny_total"),
            "probes": {k: {"http_status": v.get("http_status"),
                           "note": v.get("note") or ("skipped" if v.get("skipped") else None)}
                       for k, v in teacher_check.get("probes", {}).items()},
        }

    out["gpu"] = _gpu_memory()
    out["stages"] = _stage_lines()
    return out


@app.get("/api/ledger")
def ledger():
    path = REPO / "runs/ledger.csv"
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


@app.get("/api/teacher")
def teacher():
    return {
        "config": _read_yaml(REPO / "configs/teacher.yaml"),
        "check": _read_json(REPO / "reports/teacher_check.json"),
    }


@app.get("/api/episodes")
def episodes():
    return _scan_episodes()


@app.get("/api/episode/detail")
def episode_detail(path: str = Query(...)):
    p = (REPO / path).resolve()
    if not p.is_relative_to(REPO / "runs") or ".git" in p.parts:
        raise HTTPException(400, "episode must be under runs")
    meta = _episode_metadata(p)
    if not p.is_dir() or not (meta or list(p.glob("transcript_*.json")) or
                              (p / "episode_done.json").is_file() or (p / "result.json").is_file()):
        raise HTTPException(404, "episode not found")
    detail: dict = {"path": p.relative_to(REPO).as_posix()}
    if meta:
        detail["episode"] = meta
        detail["episode_result"] = _read_json(p / "episode_result.json")
        detail["turns"] = [f.relative_to(REPO).as_posix() for f in sorted((p / "turns").glob("turn_*.json"))
                           if re.fullmatch(r"turn_[0-9]+\.json", f.name)]
    for name in ("transcript.json", "result.json", "episode_done.json"):
        f = p / name
        if f.exists():
            detail[name.replace(".json", "")] = _read_json(f)
    transcripts = (sorted(f for f in (p / "eval/live/eps").rglob("transcript_*.json")
                          if ".stale_" not in f.as_posix()) if meta else sorted(p.glob("transcript_*.json")))
    if transcripts:
        detail["transcript"] = _read_json(transcripts[-1])
        detail["transcript_file"] = transcripts[-1].name
    images = sorted(f.relative_to(REPO).as_posix() for f in p.rglob("*")
                    if f.suffix.lower() in IMAGE_EXTS)
    detail["images"] = images[:200]
    logs = sorted(f.relative_to(REPO).as_posix() for f in (p.rglob("*.log") if meta else p.glob("*.log")))
    detail["logs"] = logs
    return detail


@app.get("/api/episode/turn")
def episode_turn(path: str = Query(...)):
    p = (REPO / path).resolve()
    if (Path(path).is_absolute() or not p.is_relative_to(REPO / "runs") or p.parent.name != "turns"
            or not re.fullmatch(r"turn_[0-9]+\.json", p.name)
            or not _episode_metadata(p.parent.parent)):
        raise HTTPException(400, "expected a collection episode turn")
    turn = _read_json(p)
    if not isinstance(turn, dict):
        raise HTTPException(404, "turn not found")
    return turn


def _episode_metadata(directory: Path):
    rel = directory.relative_to(REPO / "runs").parts
    if len(rel) == 6 and rel[1] == "tasks" and rel[4] == "episodes":
        record = _read_json(directory / "episode.json")
        if (isinstance(record, dict) and record.get("run_id") == rel[0]
                and record.get("episode_id") == rel[-1] and "task_id" in record and "init_id" in record):
            return record
    return None


@app.get("/api/file")
def file_view(path: str = Query(...)):
    p = _safe_path(path)
    if not p.exists():
        raise HTTPException(404, path)
    if p.suffix.lower() in IMAGE_EXTS:
        return FileResponse(p)
    raise HTTPException(400, "use /api/logtail for text files")


@app.get("/api/logtail", response_class=PlainTextResponse)
def logtail(path: str = Query(...), lines: int = Query(200, le=2000)):
    p = _safe_path(path)
    if not p.exists():
        raise HTTPException(404, path)
    data = p.read_bytes()[-2_000_000:]
    return "\n".join(data.decode(errors="replace").splitlines()[-lines:])


# ---------------------------------------------------------------------------
# interactive operations (single active op; see roboforge.dashboard.ops)
# ---------------------------------------------------------------------------

@app.get("/api/ops/teacher_tasks")
def teacher_tasks():
    return [{"task_id": row["task_id"], "val_init_ids": row["val_init_ids"]}
            for row in ops.pilot_config()[1] if row.get("val_init_ids")]


@app.post("/api/ops/env_check")
def ops_env_check(gpu: int = Query(1)):
    return ops.run_env_check(gpu)


@app.post("/api/ops/teacher_episode")
def ops_teacher_episode(payload: dict = Body(...)):
    tasks = teacher_tasks()
    if not tasks:
        raise HTTPException(400, "no configured pilot validation tasks")
    task_id = payload.get("task_id", tasks[0]["task_id"])
    selected = next((t for t in tasks if t["task_id"] == task_id), None)
    if selected is None:
        raise HTTPException(400, "task outside the configured pilot validation split")
    val_inits = selected["val_init_ids"]
    try:
        init = int(payload.get("init_id", val_inits[0]))
        gpu = int(payload.get("gpu", 1))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "init_id and gpu must be integers") from exc
    if init not in val_inits:
        raise HTTPException(400, f"init_id must be one of {val_inits} (val split)")
    run_id = payload.get("run_id")
    if run_id is not None and not isinstance(run_id, str):
        raise HTTPException(400, "run_id must be a string")
    return ops.run_teacher_episode(task_id, init, gpu, run_id=run_id)


@app.post("/api/ops/stop")
def ops_stop():
    return ops.stop_op()


@app.get("/api/ops/status")
def ops_status():
    return ops.op_status()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _read_yaml(path: Path):
    try:
        import yaml
        return yaml.safe_load(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def _gpu_memory():
    try:
        txt = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        rows = []
        for line in txt.strip().splitlines():
            idx, used, total, util = [x.strip() for x in line.split(",")]
            rows.append({"index": int(idx), "used_mib": int(used),
                         "total_mib": int(total), "util_pct": int(util)})
        return rows
    except Exception:  # noqa: BLE001
        return None


def _stage_lines():
    prog = REPO / "PROGRESS.md"
    if not prog.exists():
        return []
    return [l.rstrip() for l in prog.read_text(encoding="utf-8").splitlines()][:60]


def _scan_episodes() -> list[dict]:
    """Find episode dirs under runs/: any directory holding episode_done.json,
    result.json or transcript_*.json."""
    runs = REPO / "runs"
    found: list[Path] = []
    episodes = []
    if not runs.exists():
        return []
    for root, dirs, files in os.walk(runs):
        d = Path(root)
        if "episode.json" in files and (meta := _episode_metadata(d)):
            # The nested upstream eval tree contains the same attempt.
            dirs.clear()
            rel = d.relative_to(REPO).as_posix()
            result = _read_json(d / "episode_result.json") or {}
            solved = result.get("solved") if result.get("final_reward") in (0, 1) else None
            status = ("solved" if solved is True else "failed" if solved is False else
                      result.get("end_reason") or "running")
            episodes.append({**meta, "run": meta["run_id"], "episode_dir": rel, "path": rel,
                             "suite": d.parents[2].name, "task": d.parents[1].name,
                             "seed": f"seed_{meta['init_id']:03d}", "attempt": meta["episode_id"],
                             "done": bool(result), "solved": solved, "status": status,
                             "agent_error": result.get("agent_error"),
                             "log_mtime": (d / "episode.json").stat().st_mtime,
                             "n_images": sum(f.suffix.lower() in IMAGE_EXTS for f in d.rglob("*"))})
            continue
        if ("episode_done.json" in files or "result.json" in files
                or any(f.startswith("transcript_") and f.endswith(".json") for f in files)):
            found.append(d)
    for d in found:
        rel = d.relative_to(REPO).as_posix()
        rel_parts = d.relative_to(runs).parts
        # CPU mock runs (P0_MOCK, synthetic result.json) are NOT robot episodes:
        # mixing them into success counts would report mock as real (AGENTS.md).
        if rel_parts and rel_parts[0].startswith("cpu-"):
            continue
        ep: dict = {"path": rel, "run": rel_parts[0] if rel_parts else ""}
        # parse the rpent_libero layout: local/<suite>/task_XX/seed_XXX/attempt_XX
        if len(rel_parts) >= 5 and rel_parts[-5] == "local":
            ep.update(dict(zip(("suite", "task", "seed", "attempt"), rel_parts[-4:])))
        solved = None
        transcripts = sorted(d.glob("transcript_*.json"))
        if transcripts:
            t = _read_json(transcripts[-1]) or {}
            ep["model"] = t.get("model")
            invalid = classify_failure(t.get("agent_error")) == "infrastructure" or ops.provider_refusal(t.get("agent_error"))
            if isinstance(t.get("solved"), bool) and not invalid:
                solved = t["solved"]
            ep["agent_error"] = t.get("agent_error")
        result = _read_json(d / "result.json") if (d / "result.json").exists() else None
        if solved is None and result is not None and result.get("valid", True):
            if isinstance(result.get("solved"), bool):
                solved = result["solved"]
            elif result.get("reward") is not None:
                solved = result["reward"] == 1.0
        done = (d / "episode_done.json").exists()
        ep.update({"solved": solved, "done": done,
                   "status": ("solved" if solved is True else
                              "failed" if solved is False else
                              "running" if not done else "unknown")})
        log = d / "episode.log"
        if log.exists():
            try:
                ep["log_mtime"] = log.stat().st_mtime
                ep["log_size"] = log.stat().st_size
            except OSError:
                pass
        n_images = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        ep["n_images"] = n_images
        episodes.append(ep)
    episodes.sort(key=lambda e: e.get("log_mtime") or 0, reverse=True)
    return episodes
