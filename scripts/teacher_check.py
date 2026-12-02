#!/usr/bin/env python3
"""Cost-gated teacher validation against the Qiniu OpenAI-compatible API.

Paid inference is explicit and manual: never part of smoke.sh, never run by CI.
Refuses to spend unless src/roboforge/api_gate.gate_status() passes, reserves the
worst-case probe cost up front, and appends every response's usage to
reports/api_ledger.json (cumulative, atomic writes).

Probes (each tiny; whole run well under 0.2 CNY at published rates):
  P1 text chat completion          (critical: baseline)
  P2 image_url multimodal input    (critical: RPent sends camera images every turn)
  P3 tools array -> tool_calls     (critical: pydantic-ai parses native OpenAI tool_calls only)
  P4 body top_k                    (informational: expected reject; justifies dropping --top-k)
  P5 max_tokens 32768              (informational: decides 32768 vs 8192 default)
  P6 temperature/top_p/presence_penalty/seed (informational, per field)
  P7 reasoning_effort              (informational)

Usage:
  .venv/bin/python scripts/teacher_check.py [--budget-check-only] [--skip-p5]
Exit codes: 0 ok / 2 gate refused / 3 provider blocked (teacher-choice problem).
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from roboforge import api_gate  # noqa: E402

# Fixed provider endpoint: prevents accidentally forwarding the key elsewhere.
BASE_URL = "https://api.qnaigc.com/v1"
DEFAULT_MODEL = "qwen/qwen3.8-flash-next"
PROBE_IN_TOKENS = 2000          # worst-case input estimate per probe (prompt + image)
MAX_TOKENS_DEFAULT = 64         # probe reply cap (P5 overrides deliberately)


def tiny_png_data_url(size: int = 32) -> str:
    """A valid solid-color RGB PNG as a data URI (stdlib only, no PIL).

    32x32: the endpoint rejects images with height/width <= 10 (observed 2026-12-02:
    "height:8 or width:8 must be larger than 10"). RPent sends 256x256 camera frames.
    """
    width = height = size
    # One red row: filter byte 0 + width RGB pixels.
    row = b"\x00" + b"\xff\x00\x00" * width
    raw = row * height

    def chunk(ctype: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + ctype
            + data
            + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def http_json(method: str, path: str, payload: dict | None, api_key: str, timeout_s: int = 120,
              retries: int = 3, backoff_s: float = 15.0):
    """One HTTP round trip with 429 backoff (the endpoint enforces RPM limits;
    observed 2026-12-02). 429 responses carry no usage, so retries cost nothing.
    Returns (status, parsed_json_or_None, error_text)."""
    import time

    for attempt in range(retries + 1):
        req = urllib.request.Request(
            BASE_URL + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            method=method,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.status, json.loads(resp.read().decode()), None
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:2000]
            if e.code == 429 and attempt < retries:
                wait = backoff_s * (attempt + 1)
                print(f"    429 rate limit; waiting {wait:.0f}s before retry {attempt + 2}/{retries + 1}")
                time.sleep(wait)
                continue
            return e.code, None, body
        except Exception as e:  # transport-level
            return None, None, f"{type(e).__name__}: {e}"
    return None, None, "unreachable"


def chat_body(model: str, messages: list, **extra) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS_DEFAULT}
    body.update(extra)
    return body


def worst_case(probe_max_tokens: int) -> float:
    return api_gate.worst_case_probe_cost_cny(
        max_tokens_per_probe=probe_max_tokens,
        n_probes=1,
        in_tokens_per_probe=PROBE_IN_TOKENS,
    )


def run_probe(name: str, env: dict, payload_builder, probe_max_tokens: int, ledger_path, analyze=None):
    """Gate, send, record. Returns (ok, verdict_dict). `analyze(data)` adds extra
    verdict fields from the parsed response (only called on HTTP 200)."""
    planned = worst_case(probe_max_tokens)
    gate = api_gate.gate_status(env=env, ledger_path=ledger_path, planned_cost_cny=planned)
    if not gate.ok:
        return False, {"probe": name, "skipped": "gate", "reasons": gate.reasons}

    model = env.get("QINIU_MODEL") or DEFAULT_MODEL
    status, data, err = http_json("POST", "/chat/completions", payload_builder(model), env["QINIU_API_KEY"])

    usage = (data or {}).get("usage") or {}
    cost = api_gate.estimate_cny(usage) if usage else 0.0
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "probe": name,
        "http_status": status,
        "ok": status == 200,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cost_cny": round(cost, 6),
        "served_model": (data or {}).get("model"),
    }
    api_gate.append_ledger(record, ledger_path)

    verdict = {"probe": name, "http_status": status, "served_model": record["served_model"],
               "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                         "completion_tokens": usage.get("completion_tokens")},
               "cost_cny": record["cost_cny"]}
    if status == 200 and analyze is not None:
        verdict.update(analyze(data))
    if status is not None and status >= 400 and err:
        verdict["error_excerpt"] = err[:300]
    import time
    time.sleep(3)  # be polite: the endpoint enforces RPM limits (observed 2026-12-02)
    return status == 200, verdict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget-check-only", action="store_true",
                        help="print the gate verdict and cumulative spend; no network")
    parser.add_argument("--skip-p5", action="store_true",
                        help="skip the max_tokens=32768 probe (highest worst-case cost)")
    parser.add_argument("--ledger", default=str(api_gate.LEDGER_PATH))
    args = parser.parse_args()

    env = {}
    env_file = REPO / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip())
    import os
    for k in ("QINIU_API_KEY", "QINIU_MODEL", "RTF_ALLOW_PAID_API", "RTF_API_BUDGET_CNY"):
        if k in os.environ:
            env[k] = os.environ[k]

    teacher_cfg = api_gate.load_teacher_config()
    gate = api_gate.gate_status(env=env, teacher_cfg=teacher_cfg, ledger_path=args.ledger,
                                planned_cost_cny=0.0)
    print(f"gate: {'OK' if gate.ok else 'REFUSED'} | spent so far {gate.spend_cny:.4f} / "
          f"{gate.budget_cny:.4f} CNY")
    if not gate.ok:
        for r in gate.reasons:
            print("  - " + r)
        if args.budget_check_only:
            return 2
        print("refusing to spend; fix the gate conditions first")
        return 2
    if args.budget_check_only:
        return 0

    # --- zero-cost key check -------------------------------------------------
    status, data, err = http_json("GET", "/models", None, env["QINIU_API_KEY"])
    if status != 200:
        print(f"key check failed: GET /models -> {status} {err}")
        return 3
    model_ids = [m.get("id") for m in (data.get("data") or [])]
    model = env.get("QINIU_MODEL") or DEFAULT_MODEL
    if model not in model_ids:
        print(f"model {model!r} not in the authenticated catalog; refusing to spend")
        return 3
    print(f"key check: OK, {len(model_ids)} models visible, {model} available")

    results: dict = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "model": model, "base_url": BASE_URL, "probes": {}}
    ok_all_critical = True

    tiny_png = tiny_png_data_url()

    def note(name, ok, verdict):
        results["probes"][name] = verdict
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}: {verdict.get('http_status')} "
              f"cost={verdict.get('cost_cny', 0.0):.4f} CNY"
              + (f" | {verdict.get('note')}" if verdict.get("note") else ""))

    # P1 text
    ok, v = run_probe("p1_text", env,
                      lambda m: chat_body(m, [{"role": "user", "content": "Reply with exactly: OK"}]),
                      MAX_TOKENS_DEFAULT, args.ledger)
    note("p1_text", ok, {**v, "note": "text chat completion"})
    ok_all_critical &= ok

    # P2 vision (critical)
    ok2, v2 = run_probe("p2_vision", env,
                        lambda m: chat_body(m, [{"role": "user", "content": [
                            {"type": "text", "text": "What color dominates this image? One word."},
                            {"type": "image_url", "image_url": {"url": tiny_png}},
                        ]}]),
                        MAX_TOKENS_DEFAULT, args.ledger)
    v2["note"] = "image_url data URI accepted" if ok2 else "IMAGE INPUT REJECTED -> teacher-choice blocker"
    note("p2_vision", ok2, v2)
    ok_all_critical &= ok2

    # P3 native tool_calls (critical)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }]
    def _p3_analyze(data):
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        has_calls = bool(msg.get("tool_calls"))
        return {"tool_calls_native": has_calls,
                "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason")}

    ok3, v3 = run_probe("p3_tool_calls", env,
                        lambda m: chat_body(
                            m, [{"role": "user", "content": "Call get_weather for Tokyo in celsius."}],
                            tools=tools, tool_choice="auto"),
                        MAX_TOKENS_DEFAULT, args.ledger, analyze=_p3_analyze)
    native = v3.get("tool_calls_native", False)
    v3["note"] = ("native tool_calls present" if ok3 and native
                  else "200 but NO native tool_calls -> pydantic-ai cannot drive the toolkit"
                  if ok3 else "TOOLS REJECTED -> teacher-choice problem")
    note("p3_tool_calls", ok3 and native, v3)
    ok_all_critical &= (ok3 and native)

    # P4 top_k (informational; expected reject)
    ok4, v4 = run_probe("p4_top_k", env,
                        lambda m: chat_body(m, [{"role": "user", "content": "Reply with exactly: OK"}],
                                            top_k=20),
                        MAX_TOKENS_DEFAULT, args.ledger)
    v4["note"] = "body top_k accepted" if ok4 else "body top_k rejected (expected; variant drops --top-k)"
    note("p4_top_k", ok4, v4)

    # P5 max_tokens 32768 (informational; skipped with --skip-p5)
    if args.skip_p5:
        results["probes"]["p5_max_tokens"] = {"skipped": True}
        print("[SKIP] p5_max_tokens (--skip-p5)")
    else:
        ok5, v5 = run_probe("p5_max_tokens", env,
                            lambda m: chat_body(m, [{"role": "user", "content": "Reply with exactly: OK"}],
                                                max_tokens=32768),
                            32768, args.ledger)
        v5["note"] = "max_tokens=32768 accepted" if ok5 else "max_tokens=32768 rejected -> keep 8192 default"
        note("p5_max_tokens", ok5, v5)

    # P6 sampling fields, one at a time (informational)
    for field, value in (("temperature", 1.0), ("top_p", 0.95),
                         ("presence_penalty", 1.5), ("seed", 3407)):
        okf, vf = run_probe(f"p6_{field}", env,
                            lambda m, f=field, val=value: chat_body(
                                m, [{"role": "user", "content": "Reply with exactly: OK"}], **{f: val}),
                            16, args.ledger)
        vf["note"] = f"{field}={value} accepted" if okf else f"{field}={value} rejected"
        note(f"p6_{field}", okf, vf)

    # P7 reasoning_effort (informational)
    ok7, v7 = run_probe("p7_reasoning_effort", env,
                        lambda m: chat_body(m, [{"role": "user", "content": "Reply with exactly: OK"}],
                                            reasoning_effort="low"),
                        16, args.ledger)
    v7["note"] = "reasoning_effort=low accepted" if ok7 else "reasoning_effort rejected -> use default (none)"
    note("p7_reasoning_effort", ok7, v7)

    # --- summary + persisted artifacts --------------------------------------
    spend = api_gate.total_spend_cny(args.ledger)
    results["spend_cny_total"] = round(spend, 4)
    results["critical_ok"] = ok_all_critical
    report_path = REPO / "reports" / "teacher_check.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2) + "\n")

    new_status = "inference_validated" if ok_all_critical else "inference_blocked:vision_or_tools"
    _update_teacher_yaml(new_status, results)

    print(f"\ntotal probe spend: {spend:.4f} CNY | report: {report_path}")
    print(f"configs/teacher.yaml status -> {new_status}")
    if not ok_all_critical:
        print("\nTeacher-choice problem: vision or native tool_calls failed.")
        print("Do NOT silently switch models -- report to the owner (docs/teacher.md policy).")
        return 3

    print("\nReady-to-paste for docs/teacher.md (add manually in the evidence commit):")
    print(markdown_snippet(results))
    return 0


def _update_teacher_yaml(new_status: str, results: dict) -> None:
    """Targeted line edits: preserve the file's comments; append findings."""
    probes = results["probes"]
    served_model = probes.get("p1_text", {}).get("served_model")
    p = REPO / "configs" / "teacher.yaml"
    lines = p.read_text().splitlines()
    out = []
    for line in lines:
        if line.startswith("status:"):
            out.append(f"status: {new_status}")
        elif line.startswith("paid_inference_enabled:"):
            out.append("paid_inference_enabled: true")
        elif line.startswith("api_budget_cny:"):
            out.append("api_budget_cny: 50")
        elif line.split(":")[0] in ("checked_at", "served_model", "vision_ok",
                                    "tool_calls_native", "top_k_accepted",
                                    "max_tokens_accepted", "validated_base_url"):
            continue
        else:
            out.append(line)
    out.append(f"checked_at: '{datetime.now(timezone.utc).isoformat(timespec='seconds')}'")
    if served_model:
        out.append(f"served_model: {served_model}")
    out.append(f"validated_base_url: {results['base_url']}")
    out.append(f"vision_ok: {probes.get('p2_vision', {}).get('http_status') == 200}")
    out.append(f"tool_calls_native: {probes.get('p3_tool_calls', {}).get('tool_calls_native', False)}")
    out.append(f"top_k_accepted: {probes.get('p4_top_k', {}).get('http_status') == 200}")
    p5 = probes.get("p5_max_tokens", {})
    out.append(f"max_tokens_accepted: {'unknown_skipped' if p5.get('skipped') else (p5.get('http_status') == 200)}")
    p.write_text("\n".join(out) + "\n")


def markdown_snippet(results: dict) -> str:
    probes = results["probes"]

    def flag(name):
        v = probes.get(name, {})
        if v.get("skipped"):
            return "skipped"
        return "ok" if v.get("http_status") == 200 else f"rejected ({v.get('http_status')})"

    p6 = {f: flag(f"p6_{f}") for f in ("temperature", "top_p", "presence_penalty", "seed")}
    return f"""### Inference validation — {results['ts']} (scripts/teacher_check.py)

Model `{results['model']}` at `{results['base_url']}`: text OK, vision {flag('p2_vision')},
native tool_calls {flag('p3_tool_calls')}; top_k {flag('p4_top_k')}; max_tokens=32768 {flag('p5_max_tokens')};
sampling fields {p6}; reasoning_effort {flag('p7_reasoning_effort')}. Served model id recorded as
`{probes.get('p1_text', {}).get('served_model', 'n/a')}`. Probe spend {results['spend_cny_total']} CNY
(ledger: reports/api_ledger.json)."""


if __name__ == "__main__":
    sys.exit(main())
