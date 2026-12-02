"""Interactive operations for the local dashboard (single-active-op, loopback only).

Two operations, both running project scripts as background subprocesses:
  - p0_env_check: real EGL reset/render/step verification (no API spend).
  - teacher_episode: ONE teacher eval episode through the pilot harness variant
    (paid API; refuses unless the cost gate passes).

Only one operation runs at a time; its state is tracked in-process. Logs tail from
the run directory; the teacher episode's cost is gated via src.roboforge.api_gate.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

# Repository root (same resolution as app.py; defined here to avoid a circular import).
REPO = Path(__file__).resolve().parents[3]

# Env hygiene: never let another project's session variables leak into our runs.
_STRIPPED = ("LIBERO_CONFIG_PATH", "LIBERO_HOME", "LIBERO_PYTHON")


def _clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _STRIPPED}
    env["XDG_CACHE_HOME"] = os.path.expanduser("~/.cache")
    env.pop("CUDA_VISIBLE_DEVICES", None)  # servers/eps pin devices themselves
    dotenv = REPO / ".env"
    if dotenv.exists():
        for line in dotenv.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip())
    if extra:
        env.update(extra)
    return env


class OpState:
    def __init__(self):
        self.lock = threading.Lock()
        self.procs: list[subprocess.Popen] = []
        self.kind: str | None = None
        self.run_dir: str | None = None
        self.started: float | None = None
        self.returncode: int | None = None
        self.detail: dict = {}

    def snapshot(self) -> dict:
        with self.lock:
            live = [p for p in self.procs if p.poll() is None]
            running = bool(live)
            if self.procs and not live and self.returncode is None:
                self.returncode = self.procs[-1].returncode
            return {
                "kind": self.kind,
                "run_dir": self.run_dir,
                "running": running,
                "returncode": self.returncode,
                "elapsed_s": round(time.time() - self.started, 1) if self.started else None,
                "detail": self.detail,
            }


STATE = OpState()


def _spawn(cmd: list[str], log_path: Path, env_extra: dict | None = None) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")
    return subprocess.Popen(
        cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, env=_clean_env(env_extra), start_new_session=True)


def _start(kind: str, procs: list[subprocess.Popen], run_dir: Path, detail: dict):
    with STATE.lock:
        if any(p.poll() is None for p in STATE.procs):
            raise HTTPException(409, f"operation {STATE.kind!r} is still running; stop it first")
        run_dir.mkdir(parents=True, exist_ok=True)
        STATE.procs = procs
        STATE.kind = kind
        STATE.run_dir = str(run_dir.relative_to(REPO))
        STATE.started = time.time()
        STATE.returncode = None
        STATE.detail = detail
        return STATE.snapshot()


def run_env_check(gpu: int) -> dict:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = REPO / "runs" / f"p0-real-dashboard-{ts}"
    rpent_env = (REPO / ".env").exists() and _read_env_key("RPENT_ENV")
    if not rpent_env or not Path(rpent_env).exists():
        raise HTTPException(400, "RPENT_ENV missing or not built (see docs/setup.md)")
    cmd = ["bash", "scripts/p0_env_check.sh", "--gpu", str(gpu), "--out", str(run_dir)]
    detail = {"gpu": gpu, "suite": "libero_spatial_task", "task": 0}
    proc = _spawn(cmd, run_dir / "op.log")
    return _start("env_check", [proc], run_dir, detail)


def _read_env_key(key: str) -> str | None:
    dotenv = REPO / ".env"
    if not dotenv.exists():
        return None
    for line in dotenv.read_text().splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return None


def run_teacher_episode(task_id: str, init_id: int, gpu: int) -> dict:
    """One recorded teacher eval episode. Spawns the collection gateway (which
    records every planner call for distillation), then local_ctl eval pointed AT
    the gateway; model.url in the derived config is the gateway, so the provider
    key never reaches the harness process."""
    import sys as _sys

    _sys.path.insert(0, str(REPO / "src"))
    from roboforge import api_gate

    env_over = {"QINIU_API_KEY": os.environ.get("QINIU_API_KEY", ""),
                "RTF_ALLOW_PAID_API": os.environ.get("RTF_ALLOW_PAID_API", ""),
                "RTF_API_BUDGET_CNY": os.environ.get("RTF_API_BUDGET_CNY", "")}
    for k in list(env_over):
        dotenv_val = _read_env_key(k)
        if dotenv_val:
            env_over[k] = dotenv_val
    # worst case: one episode ~100 planner turns * ~2k in / ~0.5k out tokens
    planned = 100 * (2000 / 1000 * 0.001 + 500 / 1000 * 0.003)
    gate = api_gate.gate_status(env=env_over, ledger_path=REPO / "reports/api_ledger.json",
                               planned_cost_cny=planned)
    if not gate.ok:
        raise HTTPException(402, "cost gate refused: " + "; ".join(gate.reasons))

    model = _read_env_key("QINIU_MODEL") or "qwen/qwen3.8-flash-next"
    suite, task = task_id.rsplit("/", 1)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = REPO / "runs" / f"teacher_live_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    gateway_dir = run_dir / "gateway"

    tasks_line = json.dumps({"task_id": task_id, "suite": suite, "task": int(task),
                             # load_tasks requires non-empty init_ids even when eval
                             # only reads val_init_ids; keep 1 unused training init.
                             "init_ids": [11],
                             "val_init_ids": [int(init_id)]})
    cfg_src = (REPO / "configs/harness/rpent_teacher_api.yaml").read_text()
    cfg_src = cfg_src.replace("tasks: tasks_pilot.jsonl", "tasks: tasks_live.jsonl", 1)
    # planner goes through the recording gateway, not straight to the provider
    gw_port = 18610 + gpu
    cfg_src = cfg_src.replace("url: https://api.qnaigc.com",
                              f"url: http://127.0.0.1:{gw_port}", 1)
    (run_dir / "tasks_live.jsonl").write_text(tasks_line + "\n")
    (run_dir / "harness.yaml").write_text(cfg_src)

    rpent_env = _read_env_key("RPENT_ENV")
    if not rpent_env or not Path(rpent_env).exists():
        raise HTTPException(400, "RPENT_ENV missing or not built")

    gateway_proc = _spawn(
        [".venv/bin/python", "-m", "roboforge.gateway", "--port", str(gw_port),
         "--session-dir", str(gateway_dir), "--model", model],
        run_dir / "gateway.log")
    _wait_healthz(gw_port, timeout_s=20)

    vla_port, sam3_port, proxy_port = 18301 + gpu, 18401 + gpu, 18201 + gpu
    ctl = _spawn(
        [f"{rpent_env}/bin/python", "third_party/AgenticRoboRL/rl/local_ctl.py", "eval",
         "--config", str(run_dir / "harness.yaml"), "--run-dir", str(run_dir),
         "--weights", model, "--tag", "live", "--init-key", "val_init_ids",
         "--var", f"gpu={gpu}", "--var", f"vla_port={vla_port}",
         "--var", f"sam3_port={sam3_port}", "--var", f"proxy_port={proxy_port}"],
        run_dir / "op.log")
    detail = {"task_id": task_id, "init_id": init_id, "model": model, "gpu": gpu,
              "gateway_port": gw_port,
              "planned_cost_cny": round(planned, 4),
              "budget_left_cny": round(gate.budget_cny - gate.spend_cny, 4)}
    return _start("teacher_episode", [gateway_proc, ctl], run_dir, detail)


def _wait_healthz(port: int, timeout_s: float = 20.0) -> None:
    import time as _time
    import urllib.request as _ur

    deadline = _time.time() + timeout_s
    while _time.time() < deadline:
        try:
            with _ur.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            _time.sleep(0.5)
    raise HTTPException(500, "gateway did not become ready")


def stop_op() -> dict:
    with STATE.lock:
        live = [p for p in STATE.procs if p.poll() is None]
        if not live:
            raise HTTPException(409, "no operation running")
        if STATE.kind == "teacher_episode" and STATE.run_dir:
            (REPO / STATE.run_dir / "STOP").touch()  # local_ctl graceful stop
        for p in live:
            try:
                os.killpg(os.getpgid(p.pid), 15)
            except (ProcessLookupError, PermissionError):
                p.terminate()
        STATE.returncode = None  # resolved on next snapshot
        return STATE.snapshot()


def op_status() -> dict:
    snap = STATE.snapshot()
    if snap["run_dir"]:
        for log_name in ("op.log", "episode.log"):
            log = REPO / snap["run_dir"] / log_name
            if log.exists():
                data = log.read_bytes()[-200_000:]
                snap["log_tail"] = data.decode(errors="replace").splitlines()[-60:]
                break
        check = REPO / snap["run_dir"] / "p0_env_check.json"
        if check.exists():
            snap["env_check_result"] = json.loads(check.read_text())
        manifest = REPO / snap["run_dir"] / "gateway" / "session.jsonl"
        if manifest.exists():
            turns = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
            snap["gateway"] = {
                "turns_recorded": len(turns),
                "spend_cny": round(sum(t.get("cost_cny", 0) for t in turns), 4),
                "tool_call_turns": sum(1 for t in turns if t.get("has_tool_calls")),
                "images_recorded": sum(len(t.get("image_refs", [])) for t in turns),
            }
    return snap
