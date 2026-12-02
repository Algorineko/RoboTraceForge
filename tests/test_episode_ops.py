"""Offline process and configuration checks for the single-episode launcher."""
import json
import shutil
import threading

import pytest
import yaml
from fastapi import HTTPException

from roboforge.dashboard import ops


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
    gateway, gw_env, _ = pilot[0]
    controller, ctl_env, cmd = pilot[1]
    assert gw_env["QINIU_API_KEY"] == "test-credential"
    assert "QINIU_API_KEY" not in ctl_env
    assert ctl_env["OPENAI_API_KEY"] == "local-gateway"
    assert "CUDA_VISIBLE_DEVICES" not in ctl_env
    assert ctl_env["RPENT_ENV"] == str(ops.REPO / "runtime")
    run = ops.REPO / snapshot["run_dir"]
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
    status = ops.op_status()
    assert status["eval_report"] == report
    assert not status["running"] and status["returncode"] == 0


def test_gateway_launch_failure_leaves_no_live_child(pilot, monkeypatch):
    def failed(port, proc):
        raise HTTPException(500, "not ready")

    monkeypatch.setattr(ops, "_wait_healthz", failed)
    with pytest.raises(HTTPException):
        ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    assert len(pilot) == 1 and pilot[0][0].poll() is not None


def test_stop_preserves_controllers_service_cleanup(pilot):
    start = ops.run_teacher_episode("libero_spatial_task/0", 45, 0)
    snap = ops.stop_op()
    assert (ops.REPO / start["run_dir"] / "STOP").exists()
    assert pilot[0][0].poll() is not None
    assert pilot[1][0].poll() is None
    assert snap["running"] and snap["detail"]["stop_requested"]
