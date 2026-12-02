#!/usr/bin/env python3
"""Verify the pinned RPent LIBERO-PRO RPC environment and frozen model services.

Run inside RPENT_ENV. The JSON verdict distinguishes a complete check from a
partial diagnostic. A successful environment check is not a solved episode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ENV_TIMEOUT_S = 420
RENDER_TIMEOUT_S = 180
RESET_TIMEOUT_S = 180
ACTION_DIM = 7
CHUNK = 5
STATE_ATOL = 1e-8  # absolute tolerance for MuJoCo float64 roundoff


@contextmanager
def running_rpc(name, command, port, gpu, env, log, timeout):
    from rpent.utils.daemon import ProcessDaemon
    from rpent.utils.rpc import make_rpc_client, wait_for_ready

    # Avoid mistaking another collaborator's listening service for ours.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    cmd = [sys.executable, *command, "--transport", "http", "--host", "127.0.0.1",
           "--port", str(port), "--cuda-device", str(gpu), "--parent-watch"]
    log.parent.mkdir(parents=True, exist_ok=True)
    process = ProcessDaemon(name, cmd, env_overrides=env, log_path=str(log))
    client = make_rpc_client(f"http://127.0.0.1:{port}")
    try:
        process.start()
        wait_for_ready(client, timeout_s=timeout, daemon=process)
        try:
            yield client
        finally:
            # Give env_server's own finally block time to close the LIBERO
            # render worker before falling back to ProcessDaemon.stop().
            if process.poll() is None:
                try:
                    client.call("shutdown", timeout_s=2)
                except Exception:
                    pass
                else:
                    deadline = time.monotonic() + 10
                    while process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
    finally:
        process.stop()


def env_server(args, seed, log):
    path = Path(os.environ["RPENT_DIR"]).resolve() / "robots" / "libero" / "env_server.py"
    command = [str(path), "--suite", args.suite, "--task", str(args.task), "--seed", str(seed)]
    # RLinf selects the benchmark package at import time, including on restarts.
    env = {"LIBERO_TYPE": "pro", "ROBOT_PLATFORM": "LIBERO",
           "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
    return running_rpc("env_server", command, args.port, args.gpu, env, log, ENV_TIMEOUT_S)


def checked_reset(client, args, seed):
    expected = {"suite": args.suite, "task": args.task, "seed": seed, "max_episode_steps": 10000}
    if client.call("env.get_env_meta") != expected:
        raise ValueError(f"env server metadata disagrees with requested task or seed {seed}")
    obs, _ = client.call("env.reset", timeout_s=RESET_TIMEOUT_S)
    return obs


def reset_snapshot(client, obs):
    import numpy as np

    # Host-only evidence. The planner must never receive object-state.
    raw = client.call("env.raw_obs", timeout_s=RESET_TIMEOUT_S)
    physical = {key: np.asarray(raw[key], dtype=np.float64)
                for key in ("object-state", "robot0_proprio-state")}
    if any(value.size == 0 or not np.isfinite(value).all() for value in physical.values()):
        raise ValueError("missing or nonfinite reset state")
    images = {key: (obs[key].shape, str(obs[key].dtype), hashlib.sha256(obs[key].tobytes()).digest())
              for key in ("main_images", "wrist_images")}
    return physical, images


def save_rgb(image, path):
    import numpy as np
    from PIL import Image

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected an RGB camera frame for {path.name}")
    if image.dtype != np.uint8:
        scale = 255 if image.max() <= 1 else 1
        image = np.clip(image * scale, 0, 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def check_env(args, out, stage):
    import numpy as np

    seed = args.seed_a
    checks = stage["asserts"]
    started = time.monotonic()
    with env_server(args, seed, out / "logs" / f"env_server_seed{seed}.log") as client:
        stage["ready_s"] = round(time.monotonic() - started, 1)
        obs = checked_reset(client, args, seed)
        checks["env_meta_matches"] = True
        stage["task_language"] = client.call("env.get_task_language")
        checks["task_language_present"] = bool(stage["task_language"])
        save_rgb(obs["main_images"], out / f"reset_seed{seed}.png")
        checks["reset_returns_image"] = True
        initial = reset_snapshot(client, obs)

        rgb, depth = client.call("env.render_camera",
                                 kwargs={"camera_name": "agentview", "height": 1024,
                                         "width": 1024, "depth": True},
                                 timeout_s=RENDER_TIMEOUT_S)
        # RPent saves high-resolution agentview captures bottom-to-top.
        save_rgb(rgb[::-1], out / f"render1024_seed{seed}.png")
        stage["render_image_shape"] = list(rgb.shape)
        stage["render_pixel_std"] = float(rgb.std())
        checks["render_returns_image"] = rgb.shape == (1024, 1024, 3)
        scale = 255 if rgb.dtype != np.uint8 and rgb.max() <= 1 else 1
        checks["render_not_blank"] = bool(stage["render_pixel_std"] * scale > 2.0)
        depth = np.asarray(depth).squeeze()
        checks["render_returns_depth"] = depth.shape == rgb.shape[:2] and bool(np.isfinite(depth).all())

        step_obs, reward, terminated, truncated, _ = client.call(
            "env.step", args=(np.zeros(ACTION_DIM),), timeout_s=120)
        save_rgb(step_obs["main_images"], out / f"after_step_seed{seed}.png")
        stage["step_reward"] = float(reward)
        stage["step_terminated"] = bool(terminated)
        checks["step_not_terminated_at_start"] = not (bool(terminated) or bool(truncated))
        if checks["step_not_terminated_at_start"]:
            chunk_obs, _, terms, truncs, _ = client.call(
                "env.chunk_step", args=(np.zeros((CHUNK, ACTION_DIM)),), timeout_s=240)
            checks["chunk_step_gym5tuple"] = (chunk_obs["main_images"].shape == obs["main_images"].shape
                                              and np.shape(terms) == np.shape(truncs) == (CHUNK,))
        return initial


def check_determinism(args, out, initial, report):
    import numpy as np

    initial_state, initial_images = initial
    for seed, repeat in ((args.seed_a, True), (args.seed_b, False)):
        with env_server(args, seed, out / "logs" / f"env_server_seed{seed}_det.log") as client:
            obs = checked_reset(client, args, seed)
            state, images = reset_snapshot(client, obs)
            if not repeat:
                save_rgb(obs["main_images"], out / f"reset_seed{seed}.png")
            if any(v.shape != initial_state[k].shape for k, v in state.items()):
                raise ValueError("reset state dimensions changed")
            deltas = {k: float(np.max(np.abs(v - initial_state[k]))) for k, v in state.items()}
            detail = {"seed": seed, "state_atol": STATE_ATOL, "state_max_abs_diff": deltas,
                      "pixel_diff_keys": sorted(k for k in images if images[k] != initial_images[k])}
            if repeat:
                report["determinism_same_seed"] = detail
                report["asserts"]["same_seed_reproduces_physical_state"] = max(deltas.values()) <= STATE_ATOL
            else:
                report["determinism_diff_seed"] = detail
                report["asserts"]["diff_seed_changes_object_state"] = deltas["object-state"] > STATE_ATOL


def check_service(args, out, name, checkpoint_key, module, port):
    checkpoint = os.environ.get(checkpoint_key)
    if not checkpoint or not Path(checkpoint).exists():
        return {"ready": False, "error": f"{checkpoint_key} unset or missing"}
    log = Path("logs") / f"{name}_server.log"
    env = {checkpoint_key + "_PATH": str(Path(checkpoint).resolve())}
    started = time.monotonic()
    try:
        with running_rpc(name, ["-m", module], port, args.gpu, env, out / log, 900):
            return {"ready": True, "load_s": round(time.monotonic() - started, 1),
                    "gpu_mib_at_ready": gpu_memory_mib(args.gpu)}
    except Exception as exc:
        return {"ready": False, "error": f"{type(exc).__name__}: {exc}", "log": log.as_posix()}


def run_checks(args, out):
    stage = {"suite": args.suite, "task": args.task, "seed": args.seed_a, "asserts": {}}
    report = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "gpu": args.gpu, "suite": args.suite, "task": args.task,
              "stages": {"env_seed_a": stage}, "asserts": {}}
    try:
        initial = check_env(args, out, stage)
        stage["ok"] = bool(stage["asserts"]) and all(stage["asserts"].values())
    except Exception as exc:
        stage.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    checks = report["asserts"]
    checks.update(stage["asserts"])
    checks["env_lifecycle_completed"] = stage["ok"]
    if stage["ok"] and not args.skip_determinism:
        try:
            check_determinism(args, out, initial, report)
        except Exception as exc:
            report["determinism_error"] = f"{type(exc).__name__}: {exc}"
            checks["determinism_checked"] = False

    report["env_ok"] = all(checks.values())
    if not args.skip_services and report["env_ok"]:
        services = report["stages"]["services"] = {}
        for name, key, module, port in (
            ("pi05", "PI05_CHECKPOINT", "pi05_vla_server", args.vla_port),
            ("sam3", "SAM3_CHECKPOINT", "sam3_server", args.sam3_port),
        ):
            services[name] = check_service(args, out, name, key, "rpent.robots.components." + module, port)
            checks[name + "_ready"] = services[name]["ready"]

    if not report["env_ok"]:
        report["verdict"] = "FAIL"
    elif (not args.skip_determinism and not args.skip_services
          and checks.get("same_seed_reproduces_physical_state") and checks.get("diff_seed_changes_object_state")
          and checks.get("pi05_ready") and checks.get("sam3_ready")):
        report["verdict"] = "PASS"
    else:
        report["verdict"] = "PARTIAL"
    return report


def gpu_memory_mib(gpu):
    try:
        txt = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                       "--format=csv,noheader,nounits", "-i", str(gpu)], text=True)
        return int(txt.strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--suite", default="libero_spatial_task")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--seed-a", type=int, default=45)
    ap.add_argument("--seed-b", type=int, default=46)
    ap.add_argument("--port", type=int, default=18901)
    ap.add_argument("--vla-port", type=int, default=18301)
    ap.add_argument("--sam3-port", type=int, default=18401)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skip-services", action="store_true")
    ap.add_argument("--skip-determinism", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = run_checks(args, args.out)
    report_path = args.out / "p0_env_check.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "report": str(report_path)}))
    return {"PASS": 0, "PARTIAL": 2, "FAIL": 1}[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
