"""Launch and observe one P0 check or one recorded teacher validation episode."""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import HTTPException

from roboforge import api_gate
from roboforge.collection.harness import finalize_episode
from roboforge.collection.storage import allocate_episode, write_json

REPO = Path(__file__).resolve().parents[3]
_RUNTIME_PATHS = ("RPENT_DIR", "RPENT_ENV", "PI05_CHECKPOINT", "SAM3_CHECKPOINT")


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("LIBERO_CONFIG_PATH", "LIBERO_HOME", "LIBERO_PYTHON", "CUDA_VISIBLE_DEVICES"):
        env.pop(key, None)
    dotenv = REPO / ".env"
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env.setdefault(key.strip(), value.strip())
    env.pop("CUDA_VISIBLE_DEVICES", None)  # RPent pins devices per process.
    # local_ctl changes cwd to RPENT_DIR before starting the services and agent.
    for key in _RUNTIME_PATHS:
        if env.get(key):
            env[key] = str((REPO / Path(env[key]).expanduser()).resolve())
    no_proxy = env.get("no_proxy") or env.get("NO_PROXY", "")
    env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, ["localhost", "127.0.0.1", no_proxy]))
    return env


class OpState:
    def __init__(self):
        self.lock = threading.RLock()
        self.procs: list[subprocess.Popen] = []
        self.kind: str | None = None
        self.run_dir: str | None = None
        self.started: float | None = None
        self.detail: dict = {}
        self.finalizing = False

    def snapshot(self) -> dict:
        with self.lock:
            running = self.finalizing or any(p.poll() is None for p in self.procs)
            return {
                "kind": self.kind,
                "run_dir": self.run_dir,
                "running": running,
                "returncode": self.procs[-1].poll() if self.procs and not running else None,
                "elapsed_s": round(time.time() - self.started, 1) if self.started else None,
                "detail": dict(self.detail),
            }


STATE = OpState()


def _spawn(cmd: list[str], log_path: Path, env: dict[str, str]) -> subprocess.Popen:
    with log_path.open("ab") as log:
        return subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)


@contextmanager
def _launch(kind: str, detail: dict, *, run_id: str | None = None):
    """Reserve the dashboard slot before spawning any subprocess."""
    with STATE.lock:
        if STATE.snapshot()["running"]:
            raise HTTPException(409, f"operation {STATE.kind!r} is still running")
        if kind == "teacher_episode":
            try:
                run_dir = allocate_episode(REPO / "runs", detail["task_id"], detail["init_id"], run_id)
            except (ValueError, FileExistsError) as exc:
                raise HTTPException(400, str(exc)) from exc
            metadata = json.loads((run_dir / "episode.json").read_text(encoding="utf-8"))
            metadata.update(split="validation", model=detail["model"])
            write_json(run_dir / "episode.json", metadata)
            detail.update(run_id=metadata["run_id"], episode_id=metadata["episode_id"])
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            run_dir = REPO / "runs" / f"p0-real-dashboard-{ts}"
            run_dir.mkdir(parents=True)
        STATE.kind, STATE.detail = kind, detail
        STATE.run_dir = run_dir.relative_to(REPO).as_posix()
        STATE.procs = []
        STATE.started = time.time()
        try:
            yield run_dir
        except Exception:
            for proc in reversed(STATE.procs):
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            if kind == "teacher_episode":
                _finalize(STATE, run_dir, returncode=1)
            raise


def _check_runtime(env: dict) -> None:
    for key in _RUNTIME_PATHS:
        if not env.get(key) or not Path(env[key]).exists():
            raise HTTPException(400, f"{key} missing or not installed (see docs/setup.md)")
    if not (Path(env["RPENT_ENV"]) / "bin" / "python").is_file():
        raise HTTPException(400, "RPENT_ENV has no bin/python")


def run_env_check(gpu: int) -> dict:
    env = _clean_env()
    _check_runtime(env)
    detail = {"gpu": gpu, "suite": "libero_spatial_task", "task": 0}
    with _launch("env_check", detail) as run_dir:
        cmd = ["bash", "scripts/p0_env_check.sh", "--gpu", str(gpu), "--out", str(run_dir)]
        STATE.procs.append(_spawn(cmd, run_dir / "op.log", env))
        return STATE.snapshot()


def _finalize(state: OpState, episode_dir: Path, returncode: int) -> None:
    try:
        finalize_episode(episode_dir, episode_dir / "eval/live", returncode=returncode,
                         stopped=(episode_dir / "STOP").exists())
    except Exception as exc:
        with state.lock:
            state.detail["finalization_error"] = str(exc)


def _close_gateway_after_eval(state: OpState, controller, gateway, episode_dir: Path) -> None:
    rc = controller.wait()
    try:
        if gateway.poll() is None:
            gateway.terminate()
        gateway.wait()
        _finalize(state, episode_dir, returncode=rc)
    finally:
        with state.lock:
            state.finalizing = False


def pilot_config() -> tuple[dict, list[dict]]:
    config_dir = REPO / "configs/harness"
    cfg = yaml.safe_load((config_dir / "rpent_teacher_api.yaml").read_text(encoding="utf-8"))
    lines = (config_dir / cfg["tasks"]).read_text(encoding="utf-8").splitlines()
    return cfg, [json.loads(line) for line in lines if line.strip() and not line.lstrip().startswith("#")]


def run_teacher_episode(task_id: str, init_id: int, gpu: int, run_id: str | None = None) -> dict:
    """Launch the selected held-out pilot init; only the recording gateway gets the key."""
    env = _clean_env()
    # Preliminary estimate. The gateway also checks the budget on each model call.
    planned = api_gate.worst_case_probe_cost_cny(max_tokens_per_probe=500, n_probes=100)
    gate = api_gate.gate_status(env=env, teacher_cfg=api_gate.load_teacher_config(REPO / "configs/teacher.yaml"),
                               ledger_path=REPO / "reports/api_ledger.json", planned_cost_cny=planned)
    if not gate.ok:
        raise HTTPException(402, "cost gate refused: " + "; ".join(gate.reasons))
    _check_runtime(env)
    model = env.get("QINIU_MODEL") or "qwen/qwen3.8-flash-next"
    # The pinned upstream substitutes the model id into its shell command.
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model):
        raise HTTPException(400, "QINIU_MODEL must be a provider/model identifier")

    cfg, rows = pilot_config()
    pilot = next((row for row in rows
                  if row["task_id"] == task_id and init_id in row.get("val_init_ids", [])), None)
    if pilot is None:
        raise HTTPException(400, "task or init_id outside the configured pilot validation split")

    gw_port, vla_port, sam3_port = 18610 + gpu, 18301 + gpu, 18401 + gpu
    detail = {"task_id": task_id, "init_id": init_id, "model": model, "gpu": gpu,
              "gateway_port": gw_port, "planned_cost_cny": round(planned, 4),
              "budget_left_cny": round(gate.budget_cny - gate.spend_cny, 4)}
    with _launch("teacher_episode", detail, run_id=run_id) as run_dir:
        # Never connect an episode to a previous run's gateway or model services.
        for port in (gw_port, vla_port, sam3_port):
            try:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
            except (OSError, OverflowError) as exc:
                raise HTTPException(409, f"service port {port} unavailable") from exc

        cfg["model"]["url"] = f"http://127.0.0.1:{gw_port}"
        cfg["tasks"] = "tasks_live.jsonl"
        row = {**pilot, "val_init_ids": [init_id], "repeats": 1}
        (run_dir / cfg["tasks"]).write_text(json.dumps(row) + "\n", encoding="utf-8")
        (run_dir / "harness.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        gateway = _spawn(
            [sys.executable, "-m", "roboforge.gateway", "--port", str(gw_port),
             "--episode-dir", str(run_dir), "--model", model],
            run_dir / "gateway.log", env)
        STATE.procs.append(gateway)
        _wait_healthz(gw_port, gateway)
        controller_env = dict(env)
        controller_env.pop("QINIU_API_KEY", None)
        controller_env["OPENAI_API_KEY"] = "local-gateway"
        controller = _spawn(
            [sys.executable, "third_party/AgenticRoboRL/rl/local_ctl.py", "eval",
             "--config", str(run_dir / "harness.yaml"), "--run-dir", str(run_dir),
             "--weights", model, "--tag", "live", "--init-key", "val_init_ids",
             "--var", f"gpu={gpu}", "--var", f"vla_port={vla_port}", "--var", f"sam3_port={sam3_port}"],
            run_dir / "op.log", controller_env)
        STATE.procs.append(controller)
        worker = threading.Thread(target=_close_gateway_after_eval, args=(STATE, controller, gateway, run_dir),
                                  daemon=True)
        worker.start()
        STATE.finalizing = True
        return STATE.snapshot()


def _wait_healthz(port: int, proc: subprocess.Popen, timeout_s: float = 90.0) -> None:
    # 90 s: a cold fastapi import under load can exceed 20 s (observed on the
    # main host while other jobs were running)
    deadline = time.monotonic() + timeout_s
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise HTTPException(500, "collection gateway exited; see gateway.log")
        try:
            with local.open(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                if response.read() == b"ok":
                    return
        except OSError:
            time.sleep(0.25)
    raise HTTPException(500, "collection gateway did not become ready")


def stop_op() -> dict:
    with STATE.lock:
        if not any(p.poll() is None for p in STATE.procs):
            if STATE.finalizing:
                return STATE.snapshot()
            raise HTTPException(409, "no operation running")
        if STATE.kind == "teacher_episode":
            # local_ctl starts services in their own sessions. Let its finally
            # block reap them; stopping the gateway prevents further paid calls.
            if STATE.procs[-1].poll() is not None:
                return STATE.snapshot()  # The controller has already committed its outcome.
            STATE.detail["stop_requested"] = True
            (REPO / STATE.run_dir / "STOP").touch()
            gateway = STATE.procs[0]
            if gateway.poll() is None:
                gateway.terminate()
        else:
            try:
                os.killpg(STATE.procs[-1].pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        return STATE.snapshot()


def provider_refusal(error) -> bool:
    """The upstream adapter counts HTTP auth, budget and rate refusals as agent mistakes."""
    return bool(re.search(r"(?:status_code:\s*|Error code:\s*)(?:401|402|403|429)\b", str(error)))


def op_status() -> dict:
    snap = STATE.snapshot()
    if snap["run_dir"]:
        run_dir = REPO / snap["run_dir"]
        for log_name in ("op.log", "episode.log"):
            log = run_dir / log_name
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 200_000))
                    snap["log_tail"] = stream.read().decode(errors="replace").splitlines()[-60:]
                break
        for key, path in (("env_check_result", run_dir / "p0_env_check.json"),
                          ("eval_report", run_dir / "eval/live/report.json"),
                          ("episode_result", run_dir / "episode_result.json")):
            if path.is_file():
                try:
                    snap[key] = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue  # A live controller may still be writing its report.
        if "episode_result" in snap:
            snap["provider_refused"] = provider_refusal(snap["episode_result"].get("agent_error"))
        elif "eval_report" in snap:
            for transcript in (run_dir / "eval/live/eps").rglob("transcript_*.json"):
                if ".stale_" in transcript.as_posix():
                    continue
                try:
                    record = json.loads(transcript.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(record, dict) and provider_refusal(record.get("agent_error")):
                    snap["provider_refused"] = True
                    break
        manifest = run_dir / "gateway" / "session.jsonl"
        if manifest.exists():
            # A live writer may have flushed only a prefix of its final line.
            try:
                with manifest.open(encoding="utf-8") as stream:
                    turns = [json.loads(line) for line in stream if line.endswith("\n") and line.strip()]
                if any(not isinstance(t, dict) for t in turns):
                    raise ValueError("expected gateway request records")
            except (OSError, ValueError):
                snap["capture_read_error"] = "could not read gateway/session.jsonl"
                return snap
            snap["gateway"] = {
                "requests_recorded": len(turns),
                "turns_recorded": (sum(1 for _ in (run_dir / "turns").glob("turn_*.json"))
                                   if (run_dir / "episode.json").exists() else len(turns)),
                "successful_responses": sum(t.get("ok") is True for t in turns),
                "spend_cny": round(sum(t.get("cost_cny", 0) for t in turns), 4),
                "tool_call_turns": sum(1 for t in turns if t.get("has_tool_calls")),
                "images_recorded": sum(len(t.get("image_refs", [])) for t in turns),
            }
    return snap
