"""Offline process and configuration checks for the single-episode launcher."""
import json
import shutil
import sys
import threading
import time

import pytest
import yaml
from fastapi import HTTPException

from roboforge.dashboard import ops


def test_episode_outcome_visible_with_truncated_gateway_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ops, "REPO", tmp_path)
    state = ops.OpState()
    state.kind, state.run_dir = "teacher_episode", "runs/test"
    monkeypatch.setattr(ops, "STATE", state)
    run = tmp_path / state.run_dir
    (run / "gateway").mkdir(parents=True)
    (run / "gateway/session.jsonl").write_text("{broken}\n")
    (run / "episode_result.json").write_text('{"recording_complete":false,"final_reward":null}')
    snapshot = ops.op_status()
    assert snapshot["episode_result"]["recording_complete"] is False
    assert snapshot["capture_read_error"]


class Child:
    def __init__(self):
        self.exit_code = None
        self.exited = threading.Event()

    def poll(self):
        return self.exit_code

    def wait(self):
        assert self.exited.wait(timeout=5), "child was not reaped"
        return self.exit_code

    def finish(self, rc):
        self.exit_code = rc
        self.exited.set()

    def terminate(self):
        self.finish(-15)


def completed_status():
    deadline = time.monotonic() + 3
    while ops.STATE.snapshot()["running"] and time.monotonic() < deadline:
        time.sleep(0.005)
    status = ops.op_status()
    assert not status["running"]
    return status


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    shutil.copytree(ops.REPO / "configs", tmp_path / "configs")
    monkeypatch.setattr(ops, "REPO", tmp_path)
    monkeypatch.setattr(ops, "STATE", ops.OpState())
    for key in (*ops._RUNTIME_PATHS, "QINIU_API_KEY", "RTF_ALLOW_PAID_API", "RTF_API_BUDGET_CNY"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / "runtime/bin").mkdir(parents=True)
    (tmp_path / "runtime/bin/python").touch()
    (tmp_path / ".env").write_text(
        "QINIU_API_KEY=test-credential\nRTF_ALLOW_PAID_API=1\nRTF_API_BUDGET_CNY=1\n"
        "RPENT_DIR=runtime\nRPENT_ENV=runtime\nPI05_CHECKPOINT=runtime\n"
        "SAM3_CHECKPOINT=runtime\nCUDA_VISIBLE_DEVICES=6\n",
        encoding="utf-8",
    )
    processes = []

    def spawn(cmd, log, env):
        child = Child()
        processes.append((child, env, cmd))
        return child

    monkeypatch.setattr(ops, "_spawn", spawn)
    monkeypatch.setattr(ops, "_wait_healthz", lambda port, proc: None)
    yield processes
    for child, _, _ in processes:
        child.terminate()


def test_teacher_wiring_and_cleanup(pilot):
    snapshot = ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    assert snapshot["running"]
    gateway, gw_env, gw_cmd = pilot[0]
    controller, ctl_env, cmd = pilot[1]
    assert gw_env["QINIU_API_KEY"] == "test-credential"
    assert "QINIU_API_KEY" not in ctl_env
    assert ctl_env["OPENAI_API_KEY"] == "local-gateway"
    assert "CUDA_VISIBLE_DEVICES" not in ctl_env
    assert ctl_env["RPENT_ENV"] == str(ops.REPO / "runtime")
    run = ops.REPO / snapshot["run_dir"]
    assert gw_cmd[gw_cmd.index("--episode-dir") + 1] == str(run)
    meta = json.loads((run / "episode.json").read_text(encoding="utf-8"))
    assert snapshot["detail"]["run_id"] == meta["run_id"]
    assert snapshot["detail"]["episode_id"] == meta["episode_id"]
    assert (meta["model"], meta["split"]) == (snapshot["detail"]["model"], "validation")
    cfg = yaml.safe_load((run / "harness.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["url"] == f"http://127.0.0.1:{snapshot['detail']['gateway_port']}"
    assert cfg["eval"]["direct"] is True
    task = json.loads((run / cfg["tasks"]).read_text(encoding="utf-8"))
    assert task["val_init_ids"] == [45] and task["repeats"] == 1
    assert cmd[cmd.index("--init-key") + 1] == "val_init_ids"
    assert cmd[cmd.index("--run-dir") + 1] == str(run)
    with pytest.raises(HTTPException) as exc:
        ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    assert exc.value.status_code == 409
    assert len(pilot) == 2

    # local_ctl returns zero even if a real episode was invalid. Keep its
    # independent simulator report visible alongside the gateway records.
    (run / "eval/live").mkdir(parents=True)
    report = {"valid": 0, "success_rate": None}
    (run / "eval/live/report.json").write_text(json.dumps(report))
    controller.finish(0)
    assert gateway.exited.wait(timeout=2)
    status = completed_status()
    assert status["eval_report"] == report
    assert not status["running"] and status["returncode"] == 0
    assert status["episode_result"]["final_reward"] is None


def test_gateway_launch_failure_leaves_no_live_child(pilot, monkeypatch):
    def failed(port, proc):
        raise HTTPException(500, "not ready")

    monkeypatch.setattr(ops, "_wait_healthz", failed)
    with pytest.raises(HTTPException):
        ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    assert len(pilot) == 1 and pilot[0][0].poll() is not None
    result = ops.op_status()["episode_result"]
    assert result["returncode"] != 0 and result["final_reward"] is None


def test_stop_preserves_controllers_service_cleanup(pilot):
    start = ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    snap = ops.stop_op()
    assert (ops.REPO / start["run_dir"] / "STOP").exists()
    assert pilot[0][0].poll() is not None
    assert pilot[1][0].poll() is None
    assert snap["running"] and snap["detail"]["stop_requested"]
    pilot[1][0].finish(0)
    # Re-entry is gated until the STOP and the upstream report have been consumed.
    assert completed_status()["episode_result"]["end_reason"] == "stopped"


def test_one_named_run_accepts_separate_tasks_and_repeated_inits(pilot):
    from roboforge.dashboard import app as dashboard

    tasks = ops.REPO / "configs/harness/tasks_pilot.jsonl"
    with tasks.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"suite": "libero_spatial_task", "task": 1, "task_id": "libero_spatial_task/1",
                                 "init_ids": [11], "val_init_ids": [49]}) + "\n")
    requested = [("libero_spatial_task/0", 45), ("libero_spatial_task/0", 45), ("libero_spatial_task/1", 49)]
    paths = set()
    for task, init in requested:
        snap = dashboard.ops_teacher_episode({"task_id": task, "init_id": init, "gpu": 0, "run_id": "experiment-A"})
        assert snap["detail"]["run_id"] == "experiment-A"
        assert snap["run_dir"].startswith("runs/experiment-A/tasks/")
        assert (snap["detail"]["task_id"], snap["detail"]["init_id"]) == (task, init)
        paths.add(snap["run_dir"])
        pilot[-1][0].finish(0)
        assert pilot[-2][0].exited.wait(timeout=2)
        assert completed_status()["episode_result"]["episode_id"] == snap["detail"]["episode_id"]
    assert len(paths) == len(requested)
    with pytest.raises(HTTPException) as exc:
        dashboard.ops_teacher_episode({"task_id": requested[-1][0], "init_id": 45})
    assert exc.value.status_code == 400 and len(pilot) == 6


def test_episode_cli_forwards_one_task_and_run(monkeypatch):
    from roboforge import cli

    received = []
    monkeypatch.setattr(cli, "teacher_episode", lambda *args: received.append(args))
    monkeypatch.setattr(sys, "argv", ["roboforge", "episode", "--gpu", "0", "--task-id", "libero_spatial_task/1",
                                    "--run-id", "dec", "--init-id", "49"])
    cli.main()
    assert received == [(0, 49, "libero_spatial_task/1", "dec")]


def test_finalization_reserves_the_slot_without_blocking_status(pilot, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    finalize = ops.finalize_episode

    def slow_finalize(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=3)
        return finalize(*args, **kwargs)

    monkeypatch.setattr(ops, "finalize_episode", slow_finalize)
    state = ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    pilot[1][0].finish(0)
    try:
        assert entered.wait(timeout=2)
        assert ops.op_status()["running"]
        assert ops.stop_op()["run_dir"] == state["run_dir"]
        with pytest.raises(HTTPException) as exc:
            ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
        assert exc.value.status_code == 409 and len(pilot) == 2
        assert not (ops.REPO / state["run_dir"] / "STOP").exists()
    finally:
        release.set()
    assert completed_status()["episode_result"]["end_reason"] != "stopped"
