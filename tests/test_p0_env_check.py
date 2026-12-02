"""Regression tests for P0 verdicts; these scenarios contain no robot evidence."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_checker():
    path = Path(__file__).resolve().parents[1] / "scripts" / "p0_env_check.py"
    spec = importlib.util.spec_from_file_location("p0_env_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("failure", "expected"), [
    ("partial_env_rpc", "FAIL"), ("repeat_reset", "FAIL"), ("different_init", "FAIL"),
    ("skip_determinism", "PARTIAL"), ("skip_services", "PARTIAL"), ("sam3", "PARTIAL"),
    ("none", "PASS"),
])
def test_verdict_requires_all_round_trips(failure, expected, monkeypatch, tmp_path):
    checker = load_checker()
    args = SimpleNamespace(gpu=0, suite="libero_spatial_task", task=0, seed_a=45, seed_b=46,
                           vla_port=18301, sam3_port=18401,
                           skip_services=failure == "skip_services",
                           skip_determinism=failure == "skip_determinism")

    def check_env(args, out, stage):
        stage["asserts"]["env_meta_matches"] = True
        if failure == "partial_env_rpc":
            raise TimeoutError("step never returned")
        return {"main_images": "seed-a"}

    def check_determinism(args, out, initial, report):
        if failure == "repeat_reset":
            raise TimeoutError("restarted server failed")
        report["asserts"].update(same_seed_reproduces_physical_state=True,
                                 diff_seed_changes_object_state=failure != "different_init")

    def check_service(args, out, name, key, module, port):
        return {"ready": name != failure}

    monkeypatch.setattr(checker, "check_env", check_env)
    monkeypatch.setattr(checker, "check_determinism", check_determinism)
    monkeypatch.setattr(checker, "check_service", check_service)
    report = checker.run_checks(args, tmp_path)
    assert report["verdict"] == expected
    if expected == "FAIL":
        assert "services" not in report["stages"]


def test_restart_always_uses_libero_pro(monkeypatch, tmp_path):
    checker = load_checker()
    monkeypatch.setenv("RPENT_DIR", str(tmp_path))
    args = SimpleNamespace(suite="libero_spatial_task", task=0, port=18901, gpu=1)
    monkeypatch.setattr(checker, "running_rpc", lambda *argv: argv)
    for seed in (45, 46):
        _, cmd, port, gpu, env, _, _ = checker.env_server(args, seed, tmp_path / "env.log")
        assert cmd[-1] == str(seed)
        assert (port, gpu) == (args.port, args.gpu)
        assert env["LIBERO_TYPE"] == "pro"
