import json

import pytest

from roboforge.collection.harness import finalize_episode
from roboforge.collection.storage import write_json


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def receipt(ident, name, content):
    return {"role": "tool", "tool_call_id": ident, "name": name, "content": content}


@pytest.fixture
def attempt(tmp_path):
    episode = tmp_path / "episode"
    eval_dir = episode / "eval/live"
    transcript = eval_dir / "eps/local/libero_spatial_task/task_00/seed_045/attempt_00/transcript_x.json"
    write_json(episode / "episode.json", {"episode_id": "a", "run_id": "r",
                                          "task_id": "libero_spatial_task/0", "init_id": 45})
    view = {"id": "v", "name": "segment", "arguments": {"point": "25"}}
    grip = {"id": "g", "name": "set_gripper", "arguments": {}}
    for i, calls in enumerate(([view, grip], [])):
        write_json(episode / "turns" / f"turn_{i:03}.json", {"seq": i, "turn_index": i, "tool_calls": calls, "image_refs": [],
                   "request_path": f"gateway/requests/{i}_request.json", "response_path": f"gateway/requests/{i}_response.json"})
        messages = [] if i == 0 else [receipt("v", "segment", '{"error":"bad point"}')]
        write_json(episode / f"gateway/requests/{i}_request.json", {"messages": messages})
        write_json(episode / f"gateway/requests/{i}_response.json", {"http_status": 200})
    (episode / "gateway/session.jsonl").write_text('{"seq":0,"ok":true}\n{"seq":1,"ok":true}\n')
    write_json(transcript, {"suite": "libero_spatial_task", "task": 0, "seed": 45, "solved": True,
                            "finish": {"status": "success"}, "agent_error": None, "stats": {"turns_used": 2},
                            "messages": [receipt("g", "set_gripper", "closed"),
                                         receipt("v", "segment", '{"error":"bad point"}')]})
    write_json(eval_dir / "report.json", {"launched": 1, "valid": 1, "success_rate": 1.0})
    return episode, eval_dir, transcript


def test_receipts_are_joined_by_id_and_reward_is_from_simulation(attempt):
    ep, eval_dir, src = attempt
    write_json(src.parent.with_name("attempt_00.stale_1") / src.name, {"solved": False})
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert result["end_reason"] == "completed" and result["recording_complete"]
    assert result["final_reward"] == 1 and result["reward_source"] == "rpent_libero.binary_solved"
    assert result == load(ep / "episode_result.json")
    turn = load(ep / "turns/turn_000.json")
    segment, gripper = turn["tool_calls"]
    assert segment["execution"] == {"status": "executed", "match": "rpent_transcript",
                                    "content": '{"error":"bad point"}', "result": {"error": "bad point"}}
    assert segment["arguments"]["point"] == "25"
    assert gripper["execution"]["result"] == "closed"
    assert finalize_episode(ep, eval_dir, returncode=0) == result
    assert load(ep / "turns/turn_000.json") == turn


@pytest.mark.parametrize(("reason", "status", "error", "rc", "stop"), [
    ("api_budget", 402, "ModelHTTPError: status_code: 402, cost gate refused", 0, False),
    ("rate_limit", 429, None, 0, False),
    ("provider_error", 503, None, 1, False),
    ("infrastructure", None, None, 2, False),
    ("agent_error", None, "Unexpected tool dispatch error", 0, False),
    ("stopped", None, None, 0, True),
])
def test_interrupted_or_invalid_episode_never_receives_training_reward(attempt, reason, status, error, rc, stop):
    ep, eval_dir, src = attempt
    write_json(src, {**load(src), "solved": False, "agent_error": error})
    if status:
        write_json(ep / "attempts/attempt_0002_01.json", {"seq": 2, "http_status": status, "will_retry": False})
    result = finalize_episode(ep, eval_dir, returncode=rc, stopped=stop)
    assert result["solved"] is False and result["final_reward"] is None
    assert result["end_reason"] == reason


def test_completed_unsolved_distinct_from_teacher_finish_and_recovered_429(attempt):
    ep, eval_dir, src = attempt
    write_json(src, {**load(src), "solved": False})
    write_json(eval_dir / "report.json", {"launched": 1, "valid": 1, "success_rate": 0.0})
    write_json(ep / "attempts/attempt_0001_01.json", {"seq": 1, "http_status": 429, "will_retry": True})
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert result["end_reason"] == "completed" and result["final_reward"] == 0
    assert result["finish"]["status"] == "success" and result["solved"] is False


def test_missing_transcript_recovers_only_receipts_in_subsequent_planner_history(attempt):
    ep, eval_dir, src = attempt
    src.unlink()
    result = finalize_episode(ep, eval_dir, returncode=1)
    calls = load(ep / "turns/turn_000.json")["tool_calls"]
    assert calls[0]["execution"]["match"] == "later_planner_request"
    assert calls[1]["execution"]["status"] == "unknown"
    assert not result["recording_complete"] and result["solved"] is None and result["final_reward"] is None


def test_ambiguous_ids_and_orphans_do_not_become_execution_evidence(attempt):
    ep, eval_dir, src = attempt
    data = load(src)
    data["messages"].extend([receipt("v", "segment", "other data"), receipt("X", "finish", "text")])
    write_json(src, data)
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert not result["recording_complete"] and result["matched_receipts"] == 1
    assert load(ep / "turns/turn_000.json")["tool_calls"][0]["execution"]["match"] == "duplicate_rpent_receipt"
    assert any("no recorded call" in warning for warning in result["recording_issues"])


def test_conflicting_report_or_wrong_episode_cannot_set_reward(attempt):
    ep, eval_dir, src = attempt
    write_json(eval_dir / "report.json", {"launched": 1, "valid": 1, "success_rate": 0.0})
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert result["end_reason"] == "inconsistent_verdict" and result["final_reward"] is None
    write_json(src, {**load(src), "seed": 46})
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert result["solved"] is None and result["final_reward"] is None


def test_missing_decision_visible_from_manifest(attempt):
    ep, eval_dir, src = attempt
    data = load(src)
    data.pop("stats")
    write_json(src, data)
    (ep / "turns/turn_001.json").unlink()
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert result["final_reward"] == 1 and not result["recording_complete"]
    assert any("successful gateway requests" in issue for issue in result["recording_issues"])


def test_explicit_model_refusal_is_not_a_task_failure(attempt):
    ep, eval_dir, src = attempt
    write_json(src, {**load(src), "solved": False, "finish": None})
    write_json(ep / "gateway/requests/1_response.json", {"http_status": 200, "message": {"refusal": "declined"}})
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert result["end_reason"] == "model_refusal" and result["final_reward"] is None


def test_terminal_failed_request_still_carries_previous_tool_receipt(attempt):
    ep, eval_dir, src = attempt
    src.unlink()
    req = ep / "gateway/requests/0002_request.json"
    write_json(req, {"messages": [receipt("g", "set_gripper", '{"terminated":false}')]})
    with (ep / "gateway/session.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"seq": 2, "ok": False, "http_status": 429, "request_path": "requests/" + req.name}) + "\n")
    # Simulate loss of the attempts sidecar: the manifest still records the terminal refusal.
    result = finalize_episode(ep, eval_dir, returncode=0)
    execution = load(ep / "turns/turn_000.json")["tool_calls"][1]["execution"]
    assert execution["match"] == "later_planner_request" and execution["result"] == {"terminated": False}
    assert result["matched_receipts"] == 2 and not result["recording_complete"]
    assert result["end_reason"] == "rate_limit" and result["final_reward"] is None


@pytest.mark.parametrize("missing", ["request_path", "response_path", "image_refs"])
def test_missing_early_artifact_marks_recording_partial_only(attempt, missing):
    ep, eval_dir, _ = attempt
    path = ep / "turns/turn_000.json"
    turn = load(path)
    if missing == "image_refs":
        turn["image_refs"] = ["gateway/images/lost.png"]
        write_json(path, turn)
    else:
        (ep / turn[missing]).unlink()
    result = finalize_episode(ep, eval_dir, returncode=0)
    assert not result["recording_complete"] and result["solved"] is True
    assert result["final_reward"] == 1 and result["end_reason"] == "completed"
