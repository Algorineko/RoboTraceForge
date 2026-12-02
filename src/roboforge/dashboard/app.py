"""Read-only observation dashboard for RoboTraceForge (local use).

Serves one static page plus a small JSON API over the repo's own evidence:
runs/ledger.csv, reports/*.json, episode transcripts, logs, and live GPU memory.
Nothing here writes or mutates project state; path handling is restricted to the
repository root. Run: .venv/bin/python -m roboforge.dashboard --port 8765
"""
from __future__ import annotations

import csv
import json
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
    if not p.is_dir() or not (list(p.glob("transcript_*.json")) or
                              (p / "episode_done.json").is_file() or (p / "result.json").is_file()):
        raise HTTPException(404, "episode not found")
    detail: dict = {"path": str(p.relative_to(REPO))}
    for name in ("transcript.json", "result.json", "episode_done.json"):
        f = p / name
        if f.exists():
            detail[name.replace(".json", "")] = _read_json(f)
    transcripts = sorted(p.glob("transcript_*.json"))
    if transcripts:
        detail["transcript"] = _read_json(transcripts[-1])
        detail["transcript_file"] = transcripts[-1].name
    images = sorted(str(f.relative_to(REPO)) for f in p.rglob("*")
                    if f.suffix.lower() in IMAGE_EXTS)
    detail["images"] = images[:200]
    logs = sorted(str(f.relative_to(REPO)) for f in p.glob("*.log"))
    detail["logs"] = logs
    return detail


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

def _pilot_val_inits() -> tuple[str, list[int]]:
    tasks_file = REPO / "configs/harness/tasks_pilot.jsonl"
    for line in tasks_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        t = json.loads(line)
        return t["task_id"], t.get("val_init_ids", [])
    raise HTTPException(500, "tasks_pilot.jsonl is empty")


@app.post("/api/ops/env_check")
def ops_env_check(gpu: int = Query(1)):
    return ops.run_env_check(gpu)


@app.post("/api/ops/teacher_episode")
def ops_teacher_episode(payload: dict = Body(...)):
    task_id, val_inits = _pilot_val_inits()
    if payload.get("task_id", task_id) != task_id:
        raise HTTPException(400, f"only the pilot task {task_id!r} is enabled")
    init = int(payload.get("init_id", val_inits[0]))
    if init not in val_inits:
        raise HTTPException(400, f"init_id must be one of {val_inits} (val split)")
    gpu = int(payload.get("gpu", 1))
    return ops.run_teacher_episode(task_id, init, gpu)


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
    found: dict[str, dict] = {}
    if not runs.exists():
        return []
    for marker in ("episode_done.json", "result.json"):
        for f in runs.rglob(marker):
            d = f.parent
            found.setdefault(str(d.relative_to(REPO)), {"dir": d})
    for f in runs.rglob("transcript_*.json"):
        d = f.parent
        found.setdefault(str(d.relative_to(REPO)), {"dir": d})

    episodes = []
    for rel, info in found.items():
        d: Path = info["dir"]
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
