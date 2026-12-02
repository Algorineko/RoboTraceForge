"""Offline tests for the dashboard API internals (no server, no network)."""
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from roboforge.dashboard.app import _scan_episodes, _safe_path


def test_safe_path_rejects_traversal():
    with pytest.raises(HTTPException):
        _safe_path("../../etc/passwd")
    with pytest.raises(HTTPException):
        _safe_path(".git/config")


def test_safe_path_rejects_unknown_extension(tmp_path):
    with pytest.raises(HTTPException):
        _safe_path("runs/whatever.bin")


def test_safe_path_accepts_evidence_files():
    assert _safe_path("runs/ledger.csv").name == "ledger.csv"
    assert _safe_path("reports/teacher_check.json").name == "teacher_check.json"


def test_scan_episodes_excludes_cpu_mock():
    eps = _scan_episodes()
    for e in eps:
        assert not e["path"].startswith("runs/cpu-"), e


@pytest.mark.parametrize("error", ["environment server unavailable", "ModelHTTPError: status_code: 402, budget exhausted"])
def test_nested_real_episode_details_and_unscored_infrastructure(tmp_path, monkeypatch, error):
    import json
    from roboforge.dashboard import app as dashboard

    monkeypatch.setattr(dashboard, "REPO", tmp_path)
    directory = tmp_path / "runs/teacher_live_test/eval/live/eps/local/libero_spatial_task/task_00/seed_045/attempt_00"
    directory.mkdir(parents=True)
    (directory / "transcript_test.json").write_text(
        json.dumps({"solved": False, "agent_error": error}), encoding="utf-8")
    episode, = dashboard._scan_episodes()
    assert (episode["suite"], episode["seed"]) == ("libero_spatial_task", "seed_045")
    assert episode["solved"] is None
    assert dashboard.episode_detail(episode["path"])["transcript_file"] == "transcript_test.json"
    with pytest.raises(HTTPException):
        dashboard.episode_detail("runs")


def test_collection_episode_groups_one_attempt_with_turns(tmp_path, monkeypatch):
    from roboforge.collection.storage import allocate_episode, write_json
    from roboforge.dashboard import app as dashboard

    monkeypatch.setattr(dashboard, "REPO", tmp_path)
    ep = allocate_episode(tmp_path / "runs", "libero_spatial_task/0", 45, "dec")
    write_json(ep / "turns/turn_000.json", {"turn_index": 0, "tool_calls": []})
    write_json(ep / "eval/live/eps/local/libero_spatial_task/task_00/seed_045/attempt_00/transcript_a.json",
               {"model": "openai-chat:qwen", "solved": False})
    write_json(ep / "episode_result.json", {"end_reason": "stopped", "solved": False, "final_reward": None})
    row, = dashboard.episodes()
    assert row["path"] == ep.relative_to(tmp_path).as_posix()
    assert row["run"] == row["run_id"] == "dec" and row["episode_id"] == ep.name
    assert row["solved"] is None and row["status"] == "stopped" and row["done"]
    detail = dashboard.episode_detail(row["path"])
    assert detail["episode"]["init_id"] == 45 and detail["transcript"]["model"] == "openai-chat:qwen"
    assert detail["episode_result"]["end_reason"] == "stopped"
    turn_path, = detail["turns"]
    assert dashboard.episode_turn(turn_path)["turn_index"] == 0
    with pytest.raises(HTTPException):
        dashboard.episode_turn((ep / "episode.json").as_posix())
    with pytest.raises(HTTPException):
        dashboard.episode_turn("runs/dec/turns/turn_000.json")
