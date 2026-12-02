"""Per-decision and failed-attempt records for a single teacher episode."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from roboforge.collection.storage import write_json


def write_attempt(episode_dir: Path, seq: int, provider_attempt: int, status: int | None,
                  error: str, *, forwarded: bool, will_retry: bool = False,
                  backoff_s: float | None = None, response_path: str | None = None) -> Path:
    path = episode_dir / "attempts" / f"attempt_{seq:04d}_{provider_attempt:02d}.json"
    write_json(path, {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "seq": seq, "provider_attempt": provider_attempt, "http_status": status, "error": error,
        "forwarded": forwarded, "will_retry": will_retry, "backoff_s": backoff_s,
        "request_path": f"gateway/requests/{seq:04d}_request.json", "response_path": response_path,
    })
    return path


def write_turn(episode_dir: Path, turn_index: int, entry: dict, message: dict, messages: list) -> Path:
    """Record a successful decision. The original, unaltered model output is at response_path."""
    calls = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            calls.append({"id": call.get("id") if isinstance(call, dict) else None,
                          "name": None, "arguments": None, "arguments_raw": call})
            continue
        function = call["function"]
        raw = function.get("arguments")
        arguments = raw
        if isinstance(raw, str):
            try:
                arguments = json.loads(raw)
            except ValueError:
                pass  # The raw invalid arguments are evidence of a model error.
        calls.append({"id": call.get("id"), "name": function.get("name"),
                      "arguments": arguments, "arguments_raw": raw})
    # Historical prompts repeat images. Distinguish observations received
    # after the preceding assistant message from the complete input image list.
    current_images = []
    image_paths = set(entry["image_refs"])
    for msg in messages:
        if msg.get("role") == "assistant":
            current_images.clear()
        content = msg.get("content")
        if isinstance(content, list):
            current_images.extend("gateway/" + part["path"] for part in content if isinstance(part, dict)
                                  and part.get("type") == "image_ref" and part.get("path") in image_paths)
    path = episode_dir / "turns" / f"turn_{turn_index:03d}.json"
    write_json(path, {
        "seq": entry["seq"], "turn_index": turn_index, "ts": entry["ts"],
        "model": entry["model"], "served_model": entry["served_model"],
        "request_path": "gateway/" + entry["request_path"], "response_path": "gateway/" + entry["response_path"],
        "image_refs": ["gateway/" + ref for ref in entry["image_refs"]],
        "observation_image_refs": current_images, "finish_reason": entry["finish_reason"],
        "assistant_content": message.get("content"),
        "action_status": "tool_calls" if calls else "no_action", "tool_calls": calls,
    })
    return path
