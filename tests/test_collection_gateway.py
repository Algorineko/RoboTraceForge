"""Offline coverage of per-episode decision and attempt capture."""
import io
import json

import pytest
from fastapi.testclient import TestClient

from roboforge.gateway import gateway as gw


@pytest.fixture
def capture(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/teacher.yaml").write_text("paid_inference_enabled: true\napi_budget_cny: 1\n")
    monkeypatch.setattr(gw, "REPO", tmp_path)
    monkeypatch.setattr(gw, "SESSION", {})
    monkeypatch.setenv("QINIU_API_KEY", "fake-credential")
    monkeypatch.setenv("RTF_API_BUDGET_CNY", "1")
    monkeypatch.setenv("RTF_ALLOW_PAID_API", "1")
    monkeypatch.setattr(gw._provider, "open", lambda *a, **kw: pytest.fail("unexpected external request"))
    episode = tmp_path / "episode"
    gw.configure(None, "teacher", tmp_path / "ledger.json", episode_dir=episode)
    return TestClient(gw.app), episode


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def completion(message):
    return {"choices": [{"message": {"role": "assistant", **message},
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def test_budget_refusal_records_attempt_and_no_decision(capture, monkeypatch):
    client, episode = capture
    monkeypatch.setenv("RTF_ALLOW_PAID_API", "0")
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 402
    attempt = read(episode / "attempts/attempt_0000_00.json")
    assert attempt["seq"] == 0 and attempt["http_status"] == 402
    assert attempt["provider_attempt"] == 0 and attempt["forwarded"] is False
    assert "cost gate refused" in attempt["error"]
    assert read(episode / attempt["response_path"])["cost_cny"] == 0
    assert read(episode / attempt["request_path"])["messages"] == []
    assert not list((episode / "turns").iterdir())
    assert not gw.SESSION["ledger"].exists()


def test_failing_then_successful_requests_and_resume(capture, monkeypatch):
    client, episode = capture
    tool_calls = [
        {"id": "c1", "function": {"name": "observe", "arguments": "{}"}},
        {"id": "c2", "function": {"name": "measure", "arguments": '{"index":1}'}},
    ]
    first = completion({"tool_calls": tool_calls, "content": None})
    last = completion({"content": "stop"})
    responses = iter([(429, None, "busy", 0.1), (200, first, None, 0.1), (200, last, None, 0.1)])
    monkeypatch.setattr(gw, "_provider_post", lambda *a, **kw: next(responses))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}
    messages = [{"role": "user", "content": [image]}, {"role": "assistant", "content": "continue"},
                {"role": "user", "content": [image]}]
    payload = {"messages": messages, "temperature": 0.25}
    assert client.post("/v1/chat/completions", json=payload).status_code == 429
    assert client.post("/v1/chat/completions", json=payload).json() == first
    turn = read(episode / "turns/turn_000.json")
    assert turn["seq"] == 1 and turn["turn_index"] == 0
    assert turn["action_status"] == "tool_calls"
    assert turn["tool_calls"][1] == {"id": "c2", "name": "measure", "arguments": {"index": 1},
                                     "arguments_raw": '{"index":1}'}
    assert read(episode / turn["response_path"])["provider_response"] == first
    assert read(episode / turn["request_path"])["sampling"]["temperature"] == 0.25
    assert len(turn["image_refs"]) == 2 and turn["observation_image_refs"] == turn["image_refs"][1:]
    assert all((episode / image_path).read_bytes() == b"image" for image_path in turn["image_refs"])
    gw.configure(None, "teacher", gw.SESSION["ledger"], episode_dir=episode)
    assert client.post("/v1/chat/completions", json=payload).json() == last
    second = read(episode / "turns/turn_001.json")
    assert second["seq"] == 2 and second["turn_index"] == 1
    assert second["tool_calls"] == [] and second["action_status"] == "no_action"
    assert second["assistant_content"] == "stop"
    assert read(episode / "attempts/attempt_0000_01.json")["will_retry"] is False
    lines = [json.loads(line) for line in (episode / "gateway/session.jsonl").read_text().splitlines()]
    assert [r["turn_index"] for r in lines] == [None, 0, 1]


def test_inner_rate_limit_retry_is_durable_before_backoff(capture, monkeypatch):
    client, episode = capture
    output = completion({"content": "done"})
    reply = io.BytesIO(json.dumps(output).encode())
    reply.status = 200
    responses = iter([429, 200])

    def provider(req, timeout):
        if next(responses) == 429:
            raise gw.urllib.error.HTTPError(req.full_url, 429, "busy", {}, io.BytesIO(b"busy"))
        return reply

    def backoff(seconds):
        attempt = read(episode / "attempts/attempt_0000_01.json")
        assert attempt["seq"] == 0 and attempt["provider_attempt"] == 1
        assert attempt["backoff_s"] == seconds and attempt["will_retry"] and attempt["forwarded"]
        assert not list((episode / "turns").iterdir())

    monkeypatch.setattr(gw._provider, "open", provider)
    monkeypatch.setattr(gw.time, "sleep", backoff)
    assert client.post("/v1/chat/completions", json={"messages": []}).json() == output
    assert read(episode / "turns/turn_000.json")["seq"] == 0
    assert read(episode / "gateway/session.jsonl")["provider_attempts"] == 2
    assert len(gw.api_gate.read_ledger(gw.SESSION["ledger"])["records"]) == 1


def test_malformed_message_is_failure_not_decision(capture, monkeypatch):
    client, episode = capture
    monkeypatch.setattr(gw, "_provider_post", lambda *a, **kw: (200, {"choices": []}, None, 0.1))
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 502
    assert read(episode / "attempts/attempt_0000_01.json")["http_status"] == 502
    assert not list((episode / "turns").iterdir())
