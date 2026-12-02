from roboforge.cli import qwen_candidates


def test_discovery_preserves_provider_ids_without_silent_fallback():
    payload = {"data": [{"id": "qwen/qwen3.8-flash-next"}, {"id": "qwen3.5-9b"}, {}]}
    assert qwen_candidates(payload) == ["qwen/qwen3.8-flash-next"]
    assert qwen_candidates({"data": []}) == []
