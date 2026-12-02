#!/usr/bin/env python3
"""P0 real-environment verification (ROADMAP P0 acceptance).

Runs INSIDE RPENT_ENV (needs mujoco/rlinf/torch). Spawns RPent's own
`robots/libero/env_server.py` subprocess (MuJoCo + EGL), drives its HTTP RPC:
get_env_meta -> reset -> render_camera(1024, depth) -> step(zeros) -> chunk_step,
then verifies fixed-init determinism (same seed == identical reset obs bytes;
different seed == different obs), then checks the frozen executor (pi0.5) and
perception (SAM3) service readiness with the exact harness.yaml service commands.

Writes p0_env_check.json + PNG evidence into --out and prints PASS/PARTIAL/FAIL.
Mock evidence never counts; every assertion below is a real simulator round trip.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rpent.utils.rpc import wait_for_ready
from rpent.utils.rpc.http_rpc import HttpRpcClient

ENV_TIMEOUT_S = 420      # LiberoEnv creation + EGL init on a cold cache
RENDER_TIMEOUT_S = 180
RESET_TIMEOUT_S = 180
ACTION_DIM = 7           # robosuite OSC_POSE delta space used by RPent's LIBERO tools
CHUNK = 5                # pi0.5 num_action_chunks


class Proc:
    def __init__(self, name: str, cmd: list[str], log_path: Path, env_extra: dict):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.name, self.cmd, self.log_path = name, cmd, log_path
        self._log = open(log_path, "ab")
        env = {**os.environ, **env_extra}
        env.pop("CUDA_VISIBLE_DEVICES", None)  # servers pin devices themselves
        self.p = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.PIPE, env=env, start_new_session=True)
        self.started = time.time()

    def stop(self, grace_s: float = 15.0):
        if self.p.poll() is not None:
            return
        try:
            self.p.terminate()  # --parent-watch stdin stays open; TERM the group
        except ProcessLookupError:
            return
        try:
            self.p.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-KILL", "-s", str(os.getsid(self.p.pid))], check=False)
            self.p.wait(timeout=10)

    def ready(self, client, timeout_s: float):
        try:
            wait_for_ready(client, timeout_s=timeout_s)
        except TimeoutError as exc:
            raise TimeoutError(f"{self.name}: {exc}") from exc


def try_json_call(client, method, *args, timeout_s=120.0, **kwargs):
    return client.call(method, args=args, kwargs=kwargs or {}, timeout_s=timeout_s)


def image_from(obj) -> np.ndarray | None:
    """Find the first plausible RGB image array in an obs/render structure."""
    if isinstance(obj, np.ndarray) and obj.ndim == 3 and obj.shape[2] in (3, 4):
        return obj
    if isinstance(obj, dict):
        for k in sorted(obj):  # deterministic order
            img = image_from(obj[k])
            if img is not None:
                return img
    if isinstance(obj, (list, tuple)):
        for item in obj:
            img = image_from(item)
            if img is not None:
                return img
    return None


def save_png(arr: np.ndarray, path: Path) -> bool:
    try:
        from PIL import Image
    except ImportError:
        return False
    a = arr
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 if a.max() <= 1.0 else a, 0, 255).astype(np.uint8)
    Image.fromarray(a).save(path)
    return True


def summarize_obs(obs: dict) -> dict:
    out = {}
    for k, v in obs.items():
        if isinstance(v, np.ndarray):
            out[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
    return out


def check_env(gpu: int, suite: str, task: int, seed: int, port: int, out: Path,
              rpent_dir: Path) -> dict:
    """One full env lifecycle; returns an assertions dict."""
    res: dict = {"suite": suite, "task": task, "seed": seed, "port": port, "asserts": {}}
    log = out / "logs" / f"env_server_seed{seed}.log"
    proc = Proc(
        "env_server",
        [sys.executable, str(rpent_dir / "robots" / "libero" / "env_server.py"),
         "--transport", "http", "--host", "127.0.0.1", "--port", str(port),
         "--suite", suite, "--task", str(task), "--seed", str(seed),
         "--cuda-device", str(gpu), "--parent-watch"],
        log, {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
              # rlinf.envs.libero.utils picks the benchmark module from LIBERO_TYPE at
              # import time; the PRO suites (libero_*_task/swap/lan) only register there.
              "LIBERO_TYPE": "pro", "ROBOT_PLATFORM": "LIBERO"},
    )
    res["spawn_s"] = round(time.time() - proc.started, 1)
    try:
        client = HttpRpcClient(f"http://127.0.0.1:{port}")
        proc.ready(client, ENV_TIMEOUT_S)
        res["ready_s"] = round(time.time() - proc.started, 1)

        meta = try_json_call(client, "env.get_env_meta")
        res["env_meta"] = meta
        res["asserts"]["env_meta_matches"] = meta == {
            "suite": suite, "task": task, "seed": seed, "max_episode_steps": 10000}

        lang = try_json_call(client, "env.get_task_language")
        res["task_language"] = lang

        obs, info = try_json_call(client, "env.reset", timeout_s=RESET_TIMEOUT_S)
        res["obs_keys"] = summarize_obs(obs if isinstance(obs, dict) else {"obs": obs})
        img = image_from(obs)
        res["asserts"]["reset_returns_image"] = img is not None
        if img is not None:
            res["reset_image_shape"] = list(img.shape)
            save_png(img, out / f"reset_seed{seed}.png")

        render = try_json_call(client, "env.render_camera", "agentview", 1024, 1024, True,
                               timeout_s=RENDER_TIMEOUT_S)
        rimg = image_from(render)
        res["asserts"]["render_returns_image"] = rimg is not None
        if rimg is not None:
            res["render_image_shape"] = list(rimg.shape)
            res["render_pixel_std"] = float(rimg.std())
            res["asserts"]["render_not_blank"] = bool(rimg.std() > 2.0)
            save_png(rimg, out / f"render1024_seed{seed}.png")

        step = try_json_call(client, "env.step", np.zeros(ACTION_DIM, dtype=np.float64),
                             timeout_s=120.0)
        res["asserts"]["step_gym5tuple"] = isinstance(step, (list, tuple)) and len(step) == 5
        if res["asserts"]["step_gym5tuple"]:
            sobs, rew, term, trunc, _ = step
            res["step_reward"] = float(rew)
            res["step_terminated"] = bool(term)
            res["asserts"]["step_not_terminated_at_start"] = not bool(term)
            simg = image_from(sobs)
            if simg is not None:
                save_png(simg, out / f"after_step_seed{seed}.png")

        chunk = try_json_call(client, "env.chunk_step",
                              np.zeros((CHUNK, ACTION_DIM), dtype=np.float64),
                              timeout_s=240.0)
        res["asserts"]["chunk_step_gym5tuple"] = isinstance(chunk, (list, tuple)) and len(chunk) == 5

        res["ok"] = all(v is True for v in res["asserts"].values())
        # keep the obs for determinism comparison
        res["_reset_obs"] = {k: v for k, v in (obs if isinstance(obs, dict) else {}).items()
                             if isinstance(v, np.ndarray)}
        return res, proc, client
    except Exception as exc:  # noqa: BLE001 — record and fail this lifecycle
        res["error"] = f"{type(exc).__name__}: {exc}"
        res["ok"] = False
        return res, proc, None


def obs_fingerprint(obs: dict) -> dict:
    return {k: (v.tobytes(), list(v.shape), str(v.dtype)) for k, v in obs.items()
            if isinstance(v, np.ndarray) and v.ndim >= 2}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--suite", default="libero_spatial_task")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--seed-a", type=int, default=45)
    ap.add_argument("--seed-b", type=int, default=46)
    ap.add_argument("--port", type=int, default=18901)
    ap.add_argument("--vla-port", type=int, default=18301)
    ap.add_argument("--sam3-port", type=int, default=18401)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-services", action="store_true")
    ap.add_argument("--skip-determinism", action="store_true")
    args = ap.parse_args()

    rpent_dir = Path(os.environ["RPENT_DIR"]).resolve()
    pi05 = os.environ.get("PI05_CHECKPOINT")
    sam3 = os.environ.get("SAM3_CHECKPOINT")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": args.gpu, "suite": args.suite, "task": args.task,
        "rpent_dir": str(rpent_dir),
        "pi05_checkpoint": pi05, "sam3_checkpoint": sam3,
        "stages": {}, "asserts": {},
    }

    # --- stage 1: env lifecycle on seed A ------------------------------------
    res_a, proc_a, client_a = check_env(args.gpu, args.suite, args.task, args.seed_a,
                                        args.port, out, rpent_dir)
    report["stages"]["env_seed_a"] = {k: v for k, v in res_a.items() if not k.startswith("_")}
    report["asserts"].update(res_a["asserts"])
    env_a_ok = res_a.get("ok", False)

    # --- stage 2: fixed-init determinism -------------------------------------
    if env_a_ok and not args.skip_determinism:
        proc_a.stop()
        time.sleep(2)
        fp_a = obs_fingerprint(res_a.get("_reset_obs", {}))
        try:
            # respawn with the SAME seed -> reset obs must be byte-identical
            proc_c = Proc("env_server", [sys.executable, str(rpent_dir / "robots" / "libero" / "env_server.py"),
                          "--transport", "http", "--host", "127.0.0.1", "--port", str(args.port),
                          "--suite", args.suite, "--task", str(args.task), "--seed", str(args.seed_a),
                          "--cuda-device", str(args.gpu), "--parent-watch"],
                          out / "logs" / f"env_server_seed{args.seed_a}_det.log",
                          {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
            c = HttpRpcClient(f"http://127.0.0.1:{args.port}")
            proc_c.ready(c, ENV_TIMEOUT_S)
            obs_c, _ = try_json_call(c, "env.reset", timeout_s=RESET_TIMEOUT_S)
            fp_c = obs_fingerprint(obs_c if isinstance(obs_c, dict) else {})
            shared = set(fp_a) & set(fp_c)
            diffs = [k for k in shared if fp_a[k] != fp_c[k]]
            same = bool(shared) and not diffs
            report["determinism_same_seed"] = {
                "identical": same, "compared_keys": sorted(shared), "diff_keys": diffs}
            report["asserts"]["same_seed_identical_reset_obs"] = same
            proc_c.stop()
            time.sleep(2)

            # respawn with a DIFFERENT seed -> reset obs must differ (fixed-init semantics)
            proc_d = Proc("env_server", [sys.executable, str(rpent_dir / "robots" / "libero" / "env_server.py"),
                          "--transport", "http", "--host", "127.0.0.1", "--port", str(args.port),
                          "--suite", args.suite, "--task", str(args.task), "--seed", str(args.seed_b),
                          "--cuda-device", str(args.gpu), "--parent-watch"],
                          out / "logs" / f"env_server_seed{args.seed_b}.log",
                          {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
            d = HttpRpcClient(f"http://127.0.0.1:{args.port}")
            proc_d.ready(d, ENV_TIMEOUT_S)
            obs_d, _ = try_json_call(d, "env.reset", timeout_s=RESET_TIMEOUT_S)
            img_d = image_from(obs_d)
            if img_d is not None:
                save_png(img_d, out / f"reset_seed{args.seed_b}.png")
            fp_d = obs_fingerprint(obs_d if isinstance(obs_d, dict) else {})
            shared_d = set(fp_a) & set(fp_d)
            diff_d = [k for k in shared_d if fp_a[k] != fp_d[k]]
            different = bool(shared_d) and bool(diff_d)
            report["determinism_diff_seed"] = {"different": different, "diff_keys": diff_d}
            report["asserts"]["diff_seed_different_reset_obs"] = different
            proc_d.stop()
        except Exception as exc:  # noqa: BLE001
            report["determinism_error"] = f"{type(exc).__name__}: {exc}"
            report["asserts"]["determinism_checked"] = False
    elif env_a_ok:
        report["asserts"]["determinism_skipped"] = True
    if proc_a.p.poll() is None:
        proc_a.stop()

    # --- stage 3: executor + perception readiness ----------------------------
    if not args.skip_services:
        services: dict = {}
        if pi05 and Path(pi05).exists():
            t0 = time.time()
            vla = Proc("pi05", [sys.executable, "-m", "rpent.robots.components.pi05_vla_server",
                                "--transport", "http", "--host", "127.0.0.1",
                                "--port", str(args.vla_port), "--cuda-device", str(args.gpu)],
                       out / "logs" / "pi05_server.log",
                       {"PI05_CHECKPOINT_PATH": pi05})
            try:
                vla.ready(HttpRpcClient(f"http://127.0.0.1:{args.vla_port}"), 900)
                services["pi05"] = {"ready": True, "load_s": round(time.time() - t0, 1)}
                report["asserts"]["pi05_ready"] = True
            except Exception as exc:  # noqa: BLE001
                services["pi05"] = {"ready": False, "error": str(exc)[:300],
                                    "log": str(out / "logs" / "pi05_server.log")}
                report["asserts"]["pi05_ready"] = False
            services["pi05"]["gpu_mib_at_ready"] = gpu_memory_mib(args.gpu)
            vla.stop()
        else:
            services["pi05"] = {"ready": False, "error": "PI05_CHECKPOINT unset or missing"}
            report["asserts"]["pi05_ready"] = False

        if sam3 and Path(sam3).exists():
            t0 = time.time()
            s3 = Proc("sam3", [sys.executable, "-m", "rpent.robots.components.sam3_server",
                               "--transport", "http", "--host", "127.0.0.1",
                               "--port", str(args.sam3_port), "--cuda-device", str(args.gpu)],
                      out / "logs" / "sam3_server.log",
                      {"SAM3_CHECKPOINT_PATH": sam3})
            try:
                s3.ready(HttpRpcClient(f"http://127.0.0.1:{args.sam3_port}"), 900)
                services["sam3"] = {"ready": True, "load_s": round(time.time() - t0, 1)}
                report["asserts"]["sam3_ready"] = True
            except Exception as exc:  # noqa: BLE001
                services["sam3"] = {"ready": False, "error": str(exc)[:300],
                                    "log": str(out / "logs" / "sam3_server.log")}
                report["asserts"]["sam3_ready"] = False
            services["sam3"]["gpu_mib_at_ready"] = gpu_memory_mib(args.gpu)
            s3.stop()
        else:
            services["sam3"] = {"ready": False, "error": "SAM3_CHECKPOINT unset or missing"}
            report["asserts"]["sam3_ready"] = False
        report["stages"]["services"] = services

    # --- verdict ---------------------------------------------------------------
    core = [v for k, v in report["asserts"].items() if not k.startswith(("pi05", "sam3"))]
    report["env_ok"] = bool(core) and all(core)
    report["verdict"] = ("PASS" if (report["env_ok"]
                                    and report["asserts"].get("pi05_ready")
                                    and report["asserts"].get("sam3_ready"))
                         else "PARTIAL" if report["env_ok"] else "FAIL")
    report_path = out / "p0_env_check.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"verdict": report["verdict"], "report": str(report_path)}, indent=2))
    for k, v in report["asserts"].items():
        print(f"  {'PASS' if v is True else 'SKIP' if k.endswith('skipped') else 'FAIL'} {k}")
    return 0 if report["verdict"] == "PASS" else (1 if report["verdict"] == "FAIL" else 2)


def gpu_memory_mib(gpu: int) -> int | None:
    try:
        txt = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", str(gpu)], text=True)
        return int(txt.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
