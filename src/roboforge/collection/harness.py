"""Join RPent tool receipts to recorded planner decisions and preserve episode evidence."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path, PureWindowsPath

from .storage import write_json


def _record(path: Path, issues: list[str]) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return value
    except (OSError, ValueError):
        pass
    issues.append(f"missing or unreadable {path.name}")
    return {}


def _index_receipts(transcript: dict, issues: list[str]) -> dict:
    receipts = {}
    messages = transcript.get("messages")
    if not isinstance(messages, list):
        if transcript:
            issues.append("missing transcript messages")
        return receipts
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        ident = msg.get("tool_call_id")
        if not isinstance(ident, str) or not ident:
            issues.append("RPent tool receipt missing ID")
        elif ident in receipts:
            receipts[ident] = (None, "duplicate_rpent_receipt")
            issues.append(f"duplicate RPent receipt: {ident}")
        else:
            receipts[ident] = (msg, "rpent_transcript")
    return receipts


def _artifact(episode: Path, reference, issues: list[str]) -> Path | None:
    if not isinstance(reference, str) or not reference:
        issues.append("missing recording path")
        return None
    rel = PureWindowsPath(reference)
    path = episode.joinpath(*rel.parts).resolve()
    if rel.anchor or ".." in rel.parts or not path.is_relative_to(episode):
        issues.append("external recording path")
        return None
    try:
        present = path.is_file() and path.stat().st_size > 0
    except OSError:
        present = False
    if not present:
        issues.append(f"missing or empty recording: {rel.as_posix()}")
        return None
    return path


def _manifest(episode: Path, issues: list[str]) -> list[dict]:
    entries = []
    try:
        with (episode / "gateway/session.jsonl").open(encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if (not isinstance(entry, dict) or type(entry.get("ok")) is not bool
                        or type(entry.get("seq")) is not int):
                    raise ValueError("invalid gateway entry")
                entries.append(entry)
    except (OSError, ValueError):
        issues.append("missing or malformed gateway/session.jsonl")
    return entries


def _request_receipts(episode: Path, ref: str, wanted: set, receipts: dict, issues: list[str]):
    """Recover executed tools from later inputs, even if the provider refused a request."""
    path = _artifact(episode, ref, issues)
    if path is None:
        return
    messages = _record(path, issues).get("messages")
    if not isinstance(messages, list):
        issues.append(f"planner messages unavailable: {path.name}")
        return
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        ident = msg.get("tool_call_id")
        if isinstance(ident, str) and ident in wanted and ident not in receipts and "content" in msg:
            receipts[ident] = (msg, "later_planner_request")


def _execution(call: dict, receipts: dict, counts: Counter) -> dict:
    ident = call.get("id")
    msg, source = None, "missing_receipt"
    if not isinstance(ident, str) or not ident:
        source = "missing_call_id"
    elif counts[ident] > 1:
        source = "duplicate_call_id"
    else:
        msg, source = receipts.get(ident, (None, "missing_receipt"))
    if msg is not None:
        if msg.get("name") and msg["name"] != call.get("name"):
            msg, source = None, "tool_name_mismatch"
        elif "content" not in msg:
            msg, source = None, "missing_receipt_content"
    content = msg["content"] if msg is not None else None
    result = content
    if isinstance(content, str):
        try:
            result = json.loads(content)
        except ValueError:
            pass
    # A tool returning an error was invoked; physical motion is not implied.
    return {"status": "executed" if msg is not None else "unknown", "match": source,
            "content": content, "result": result}


def _failure_reason(error: str, http_status: int | None) -> str | None:
    text = error.lower()
    status = re.search(r"(?:status_code\s*[:=]|error code\s*:|http(?: error)?\s*[:=]?)\s*([45]\d\d)\b", text)
    if status:
        http_status = int(status[1])
    if "cost gate refused" in text or http_status == 402:
        return "api_budget"
    if http_status == 429:
        return "rate_limit"
    if http_status is not None and http_status >= 400:
        return "provider_error"
    if "timed out" in text or "timeout" in text:
        return "timeout"
    if any(word in text for word in ("environment server", "connection refused", "cuda", "mujoco", "out of memory")):
        return "infrastructure"
    return "agent_error" if error else None


def _select_transcript(episode_meta: dict, eval_dir: Path, issues: list[str]) -> tuple[dict, str | None]:
    paths = [p for p in (eval_dir / "eps").rglob("transcript_*.json")
             if not any(".stale_" in part for part in p.relative_to(eval_dir).parts)]
    if len(paths) != 1:
        issues.append(f"expected one RPent transcript; found {len(paths)}")
        return {}, None
    path = paths[0]
    transcript = _record(path, issues)
    task = f"{transcript.get('suite')}/{transcript.get('task')}"
    if ((episode_meta.get("task_id") is not None and episode_meta["task_id"] != task)
            or (episode_meta.get("init_id") is not None and episode_meta["init_id"] != transcript.get("seed"))):
        issues.append("transcript task/seed does not match the allocated episode")
        return {}, None
    return transcript, path.relative_to(eval_dir).as_posix()


def finalize_episode(episode_dir: Path, eval_dir: Path, *, returncode: int | None, stopped: bool = False) -> dict:
    """Publish one attempt result; only an observed simulator verdict can earn reward."""
    episode = Path(episode_dir).resolve()
    eval_dir = Path(eval_dir).resolve()
    issues = []
    meta = _record(episode / "episode.json", issues)
    transcript, source = _select_transcript(meta, eval_dir, issues)
    receipts = _index_receipts(transcript, issues)
    turns = []
    counts = Counter()
    for path in sorted((episode / "turns").glob("turn_*.json")):
        turn = _record(path, issues)
        calls = turn.get("tool_calls")
        if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            issues.append(f"missing or malformed tool_calls: {path.name}")
            continue
        for field in ("request_path", "response_path"):
            _artifact(episode, turn.get(field), issues)
        refs = turn.get("image_refs")
        if not isinstance(refs, list):
            issues.append(f"missing image_refs: {path.name}")
        else:
            for ref in refs:
                _artifact(episode, ref, issues)
        turns.append((path, turn))
        counts.update(c["id"] for c in calls if isinstance(c.get("id"), str))

    if not turns:
        issues.append("no recorded teacher turns")
    recorded_seqs = [turn.get("seq") for _, turn in turns]
    manifest = _manifest(episode, issues)
    if [e["seq"] for e in manifest if e["ok"]] != recorded_seqs:
        issues.append("successful gateway requests differ from recorded turns")
    expected = (transcript.get("stats") or {}).get("turns_used") if isinstance(transcript.get("stats"), dict) else None
    if type(expected) is int and expected != len(turns):
        issues.append(f"RPent observed {expected} turns; recorded {len(turns)}")
    orphan_ids = receipts.keys() - counts.keys()
    if orphan_ids:
        issues.append(f"{len(orphan_ids)} RPent receipts have no recorded call")
    attempts = sorted((episode / "attempts").glob("attempt_*.json"))
    final_attempt = _record(attempts[-1], issues) if attempts else {}
    missing = counts.keys() - receipts.keys()
    if missing:
        # Map calls to the seq of their assistant reply. A later input can
        # confirm execution even when that request produced no assistant turn.
        issued = {c["id"]: turn["seq"] for _, turn in turns if type(turn.get("seq")) is int
                  for c in turn["tool_calls"] if isinstance(c.get("id"), str) and c["id"] in missing}
        requests = {turn["seq"]: turn.get("request_path") for _, turn in turns
                    if type(turn.get("seq")) is int}
        for entry in manifest:
            ref = entry.get("request_path")
            if not entry["ok"] and isinstance(ref, str):
                requests[entry["seq"]] = "gateway/" + ref
        if type(final_attempt.get("seq")) is int and final_attempt.get("request_path"):
            requests.setdefault(final_attempt["seq"], final_attempt["request_path"])
        for seq, ref in sorted(requests.items()):
            wanted = {ident for ident, earlier in issued.items() if earlier < seq and ident not in receipts}
            if wanted:
                _request_receipts(episode, ref, wanted, receipts, issues)

    matched = total = 0
    last_seq = -1
    for path, turn in turns:
        if type(turn.get("seq")) is int:
            last_seq = max(last_seq, turn["seq"])
        for call in turn["tool_calls"]:
            call["execution"] = _execution(call, receipts, counts)
            total += 1
            matched += call["execution"]["status"] == "executed"
        write_json(path, turn)
    if matched != total:
        issues.append(f"{total - matched} calls without a unique matched receipt")

    # A 429 followed by a successful retry (same seq) is not terminal.
    terminal = manifest[-1] if manifest and not manifest[-1]["ok"] else {}
    if (type(final_attempt.get("seq")) is int and final_attempt["seq"] > terminal.get("seq", -1)
            and not final_attempt.get("will_retry")):
        terminal = final_attempt
    if terminal.get("seq", -1) <= last_seq:
        terminal = {}
    status = terminal.get("http_status")
    if type(status) is not int:
        status = None
    transport_failed = bool(terminal) and status is None
    solved = transcript.get("solved")
    if type(solved) is not bool:
        solved = None
        issues.append("missing boolean simulator verdict")
    error = transcript.get("agent_error")
    reason = _failure_reason(str(error or ""), status)
    report_path = eval_dir / "report.json"
    report = _record(report_path, issues) if report_path.is_file() else None
    if not reason and transport_failed:
        reason = "provider_error"
    if stopped:
        reason = "stopped"
    elif reason is None:
        if turns:
            last_turn = turns[-1][1]
            path = _artifact(episode, last_turn.get("response_path"), issues)
            response = _record(path, issues) if path else {}
            message = response.get("message") or {}
            if (last_turn.get("finish_reason") == "content_filter"
                    or (isinstance(message, dict) and message.get("refusal"))):
                reason = "model_refusal"
    if reason is None:
        if returncode not in (0, None):
            reason = "infrastructure"
        elif report is not None and (report.get("launched") != 1 or report.get("valid") != 1):
            reason = "infrastructure"
        elif solved is None:
            reason = "unknown"
        else:
            reason = "completed"
    reward = None
    reward_source = None
    if reason == "completed":
        if report is not None and report.get("success_rate") != int(solved):
            issues.append("eval report disagrees with RPent simulator verdict")
            reason = "inconsistent_verdict"
        else:
            reward = int(solved)
            reward_source = "rpent_libero.binary_solved"

    result = {"schema_version": 1, **{k: meta.get(k) for k in ("run_id", "task_id", "episode_id", "init_id")},
              "returncode": returncode, "solved": solved, "final_reward": reward, "reward_source": reward_source,
              "end_reason": reason, "finish": transcript.get("finish"), "agent_error": error,
              "transcript_path_from_eval_dir": source, "turns": len(turns), "tool_calls": total,
              "matched_receipts": matched, "recording_complete": not issues, "recording_issues": list(dict.fromkeys(issues))}
    write_json(episode / "episode_result.json", result)
    return result
