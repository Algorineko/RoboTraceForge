"""Offline tests for the collection gateway internals (no network)."""
import json
import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from roboforge.gateway.gateway import REPO, _strip_images, IMG_EXT  # noqa: E402
from roboforge.gateway import gateway as gw  # noqa: E402


def test_repo_root_resolution():
    assert (REPO / "src" / "roboforge" / "gateway" / "gateway.py").exists()
    assert (REPO / ".env.example").exists()


def test_strip_images_writes_refs(tmp_path, monkeypatch):
    import base64, struct, zlib

    size = 8
    row = b"\x00" + b"\xff\x00\x00" * size
    raw = row * size

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    b64 = base64.b64encode(png).decode()

    gw.SESSION["dir"] = tmp_path
    (tmp_path / "images").mkdir()

    messages = [{"role": "user", "content": [
        {"type": "text", "text": "what color"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": "?"},
    ]}]
    out, refs = _strip_images(messages, 3)
    assert len(refs) == 1
    assert refs[0] == "images/0003_m0_p1.png"
    assert (tmp_path / refs[0]).read_bytes() == png
    # the message content keeps an ordered image_ref part with hash info
    part = out[0]["content"][1]
    assert part["type"] == "image_ref"
    assert part["bytes"] == len(png)
    assert part["sha1"] and len(part["sha1"]) == 40


def test_strip_images_passthrough_text_only(tmp_path, monkeypatch):
    gw.SESSION["dir"] = tmp_path
    (tmp_path / "images").mkdir()
    messages = [{"role": "user", "content": "plain text"}]
    out, refs = _strip_images(messages, 0)
    assert refs == []
    assert out == messages


@pytest.fixture
def gateway_session(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "teacher.yaml").write_text(
        "paid_inference_enabled: true\napi_budget_cny: 1\n", encoding="utf-8")
    monkeypatch.setattr(gw, "REPO", root)
    monkeypatch.setattr(gw, "SESSION", {})
    monkeypatch.setenv("QINIU_API_KEY", "test-only")
    monkeypatch.setenv("RTF_API_BUDGET_CNY", "1")
    monkeypatch.setenv("RTF_ALLOW_PAID_API", "1")
    session = tmp_path / "episode"
    ledger = tmp_path / "ledger.json"
    gw.configure(session, "teacher", ledger)
    return TestClient(gw.app), session, ledger


def test_record_and_resume_multimodal_exchange(gateway_session, monkeypatch):
    client, session, ledger = gateway_session
    image = {"type": "image_url", "image_url": {
        "url": "data:image/png;base64,aW1hZ2U=", "detail": "low"}}
    payload = {"model": "teacher", "messages": [{"role": "user", "content": [image]}]}
    completion = {
        "id": "chat-7", "model": "teacher", "usage": {"prompt_tokens": 3100, "completion_tokens": 200},
        "choices": [{"finish_reason": "tool_calls", "message": {
            "content": "🦾夹爪", "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "inspect", "arguments": "{}"}}]}}],
    }

    def fake_post(body, key):
        assert body["messages"] == payload["messages"]
        assert body["max_tokens"] == 1024
        assert key == "test-only"
        return 200, completion, None, 0.1

    monkeypatch.setattr(gw, "_provider_post", fake_post)
    assert client.get("/v1/models").json()["data"][0]["id"] == "teacher"
    assert client.post("/v1/chat/completions", json=payload).json() == completion
    first = json.loads((session / "session.jsonl").read_text(encoding="utf-8"))
    request = json.loads((session / first["request_path"]).read_text(encoding="utf-8"))
    part = request["messages"][0]["content"][0]
    assert (session / part["path"]).read_bytes() == b"image"
    assert part["media_type"] == "image/png" and part["detail"] == "low"
    response = json.loads((session / first["response_path"]).read_text(encoding="utf-8"))
    assert response["provider_response"] == completion
    assert first["cost_cny"] == pytest.approx(0.0037)
    assert first["has_tool_calls"] is True
    gw.configure(session, "teacher", ledger)
    assert client.post("/v1/chat/completions", json=payload).status_code == 200
    records = [json.loads(row) for row in (session / "session.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["seq"] for r in records] == [0, 1]
    assert records[1]["image_refs"] != records[0]["image_refs"]
    assert [r["seq"] for r in gw.api_gate.read_ledger(ledger)["records"]] == [0, 1]


def test_reject_unapproved_call_before_forwarding(gateway_session, monkeypatch):
    client, _, ledger = gateway_session
    monkeypatch.setattr(gw, "_provider_post", lambda *args: pytest.fail("unexpected provider call"))
    for model, text, status in (("different", "hello", 400), ("teacher", "X" * 100_000, 402)):
        monkeypatch.setenv("RTF_API_BUDGET_CNY", "0.05")
        payload = {"model": model, "messages": [{"role": "user", "content": text}]}
        assert client.post("/v1/chat/completions", json=payload).status_code == status
    assert not ledger.exists()


def test_unknown_billing_recorded_on_lost_response(gateway_session, monkeypatch):
    client, session, ledger = gateway_session
    monkeypatch.setattr(gw, "_provider_post", lambda *_: (None, None, "read timed out", 3))
    result = client.post("/v1/chat/completions", json={"messages": []})
    assert result.status_code == 502
    row = json.loads((session / "session.jsonl").read_text(encoding="utf-8"))
    assert row["cost_basis"] == "reserved_usage_unknown"
    assert gw.api_gate.total_spend_cny(ledger) == row["cost_cny"] > 0


def test_provider_error_redacts_key_and_refuses_redirect(monkeypatch):
    def reject(request, timeout):
        assert request.full_url == gw.PROVIDER_BASE + "/chat/completions"
        assert request.get_header("Authorization") == "Bearer synthetic-test-key"
        raise gw.urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {},
                                        io.BytesIO(b"invalid token: synthetic-test-key"))

    monkeypatch.setattr(gw._provider, "open", reject)
    status, _, message, _ = gw._provider_post({}, "synthetic-test-key")
    assert status == 401
    assert message == "invalid token: [redacted]"
    assert gw._NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.org") is None


def test_modern_output_limit_is_budgeted_and_forwarded(gateway_session, monkeypatch):
    client, _, _ = gateway_session
    def generate(payload, _key):
        assert payload["max_tokens"] == 8192 and "max_completion_tokens" not in payload
        return 200, {"usage": {"prompt_tokens": 40, "completion_tokens": 12}}, None, 0.1
    monkeypatch.setattr(gw, "_provider_post", generate)
    request = {"messages": [], "max_completion_tokens": 8192}
    assert client.post("/v1/chat/completions", json=request).status_code == 200
    assert client.post("/v1/chat/completions", json={**request, "max_tokens": 32}).status_code == 400


def test_budget_counts_image_tokens_instead_of_base64_transport(gateway_session, monkeypatch):
    client, _, _ = gateway_session
    monkeypatch.setenv("RTF_API_BUDGET_CNY", "0.05")
    monkeypatch.setattr(gw, "_provider_post", lambda *_: (200, {"usage": {"prompt_tokens": 100}}, None, 0.1))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "AAAA" * 100_000}}
    payload = {"messages": [{"role": "user", "content": [image]}]}
    assert client.post("/v1/chat/completions", json=payload).status_code == 200
