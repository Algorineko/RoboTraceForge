"""Trajectory-collection Gateway: recording proxy between RPent's planner and the
teacher provider (P2 groundwork, distillation data source).

Sits at http://127.0.0.1:<port>/v1 and forwards chat completions to the fixed
provider endpoint, recording EVERY planner request/response pair:
  requests/NNN_request.json   messages (images stripped to images/NNN_*.png + refs),
                              tools schema, sampling params
  requests/NNN_response.json  content / tool_calls, usage, finish_reason
  session.jsonl               one line per planner call: paths, usage, cost, latency

Enforces the paid-inference cost gate per request (402 when the budget is
exhausted) and appends to the shared spend ledger (reports/api_ledger.json).
The provider key never reaches the harness process: the gateway injects it.

Not part of smoke.sh or CI; started explicitly (scripts or dashboard ops).
The provider endpoint is hard-fixed like src/roboforge/cli.py so a leaked env
var cannot redirect the key elsewhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from roboforge import api_gate  # noqa: E402

PROVIDER_BASE = "https://api.qnaigc.com/v1"   # fixed: the key must not be redirectable
DEFAULT_MODEL = "qwen/qwen3.8-flash-next"
DATA_URL_RE = re.compile(r"data:image/(png|jpe?g|webp);base64,([A-Za-z0-9+/=]+)")
IMG_EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp"}

app = FastAPI(title="RoboTraceForge collection gateway", docs_url=None, redoc_url=None)

SESSION: dict = {}


def configure(session_dir: Path, model: str, ledger_path: Path) -> None:
    SESSION["dir"] = Path(session_dir)
    SESSION["dir"].mkdir(parents=True, exist_ok=True)
    (SESSION["dir"] / "images").mkdir(exist_ok=True)
    (SESSION["dir"] / "requests").mkdir(exist_ok=True)
    SESSION["model"] = model
    SESSION["ledger"] = Path(ledger_path)
    SESSION["seq"] = 0
    SESSION["lock_file"] = SESSION["dir"] / ".lock"
    # session manifest: append-only trajectory record
    SESSION["manifest"] = open(SESSION["dir"] / "session.jsonl", "a")


def _dotenv() -> dict:
    """Parse .env once (strict KEY=VALUE, no eval) for gate + key resolution."""
    if SESSION.get("_dotenv") is None:
        vals = {}
        dotenv = REPO / ".env"
        if dotenv.exists():
            for line in dotenv.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    vals.setdefault(k.strip(), v.strip())
        SESSION["_dotenv"] = vals
    return SESSION["_dotenv"]


def _gate_env() -> dict:
    env = {k: os.environ[k] for k in ("QINIU_API_KEY", "RTF_ALLOW_PAID_API", "RTF_API_BUDGET_CNY")
           if k in os.environ}
    for k, v in _dotenv().items():
        env.setdefault(k, v)
    return env


def _api_key() -> str:
    key = _gate_env().get("QINIU_API_KEY", "")
    if not key or key == "EMPTY":
        raise HTTPException(500, "QINIU_API_KEY missing (gateway cannot forward)")
    return key


def _strip_images(messages: list, seq: int) -> tuple[list, list]:
    """Replace data-URI images with refs; write bytes to images/NNN_*.<ext>."""
    refs = []
    out = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list):
            new_parts = []
            for pi, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    m = DATA_URL_RE.search(url)
                    if m:
                        ext, b64 = IMG_EXT[m.group(1)], m.group(2)
                        import base64

                        raw = base64.b64decode(b64)
                        name = f"{seq:04d}_m{mi}_p{pi}.{ext}"
                        (SESSION["dir"] / "images" / name).write_bytes(raw)
                        ref = f"images/{name}"
                        refs.append(ref)
                        new_parts.append({"type": "image_ref", "path": ref,
                                          "sha1": hashlib.sha1(raw).hexdigest(),
                                          "bytes": len(raw)})
                        continue
                new_parts.append(part)
            out.append({**msg, "content": new_parts})
        else:
            out.append(msg)
    return out, refs


def _provider_post(payload: dict, api_key: str, timeout_s: float = 300.0):
    req = urllib.request.Request(
        PROVIDER_BASE + "/chat/completions",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode()
            return resp.status, json.loads(body), None, round(time.time() - t0, 3)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:4000]
        return e.code, None, body, round(time.time() - t0, 3)
    except Exception as e:  # noqa: BLE001
        return None, None, f"{type(e).__name__}: {e}", round(time.time() - t0, 3)


@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"


@app.get("/v1/models")
def models():
    req = urllib.request.Request(PROVIDER_BASE + "/models",
                                 headers={"Authorization": f"Bearer {_api_key()}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return JSONResponse(json.loads(resp.read().decode()))


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    if payload.get("stream"):
        raise HTTPException(400, "streaming is not supported by the collection gateway "
                                 "(the RPent api planner requests non-streaming completions)")

    # --- cost gate: reserve this call's worst case before spending -------------
    model = payload.get("model") or SESSION["model"]
    max_tokens = int(payload.get("max_tokens") or 1024)
    planned = api_gate.worst_case_probe_cost_cny(max_tokens_per_probe=max_tokens, n_probes=1)
    gate = api_gate.gate_status(env=_gate_env(), ledger_path=SESSION["ledger"],
                                planned_cost_cny=planned)
    if not gate.ok:
        raise HTTPException(402, "cost gate refused: " + "; ".join(gate.reasons))

    seq = SESSION["seq"]
    SESSION["seq"] += 1
    req_dir = SESSION["dir"] / "requests"
    images_dir = SESSION["dir"] / "images"

    messages, image_refs = _strip_images(payload.get("messages", []), seq)
    tools_sha = hashlib.sha256(json.dumps(payload.get("tools", []), sort_keys=True)
                               .encode()).hexdigest()[:16] if payload.get("tools") else None

    req_record = {
        "model": model, "messages": messages,
        "tools": payload.get("tools"), "tool_choice": payload.get("tool_choice"),
        "sampling": {k: payload.get(k) for k in
                     ("temperature", "top_p", "presence_penalty", "seed", "max_tokens",
                      "reasoning_effort", "top_k") if k in payload},
        "image_count": len(image_refs),
    }
    req_path = req_dir / f"{seq:04d}_request.json"
    req_path.write_text(json.dumps(req_record, ensure_ascii=False, indent=2) + "\n")

    forward = {**payload, "model": model}
    status, data, err, latency = _provider_post(forward, _api_key())

    usage = (data or {}).get("usage") or {}
    cost = api_gate.estimate_cny(usage) if usage else 0.0
    served = (data or {}).get("model")
    finish = ((data or {}).get("choices") or [{}])[0].get("finish_reason")

    resp_record = {"http_status": status, "error": err,
                   "message": ((data or {}).get("choices") or [{}])[0].get("message"),
                   "usage": usage, "cost_cny": round(cost, 6),
                   "served_model": served, "finish_reason": finish}
    resp_path = req_dir / f"{seq:04d}_response.json"
    resp_path.write_text(json.dumps(resp_record, ensure_ascii=False, indent=2) + "\n")

    manifest_line = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "seq": seq, "turn_index": seq, "model": model, "served_model": served,
        "http_status": status, "ok": status == 200,
        "latency_s": latency,
        "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                  "completion_tokens": usage.get("completion_tokens")},
        "cost_cny": round(cost, 6),
        "request_path": str(req_path.relative_to(SESSION["dir"])),
        "response_path": str(resp_path.relative_to(SESSION["dir"])),
        "image_refs": image_refs,
        "tools_sha256": tools_sha,
        "finish_reason": finish,
        "has_tool_calls": bool(((data or {}).get("choices") or [{}])[0].get("message", {})
                               .get("tool_calls")),
    }
    SESSION["manifest"].write(json.dumps(manifest_line, ensure_ascii=False) + "\n")
    SESSION["manifest"].flush()

    if usage:
        api_gate.append_ledger({
            "ts": manifest_line["ts"], "model": model, "probe": f"gateway:{SESSION['dir'].name}",
            "http_status": status, "ok": status == 200,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost_cny": round(cost, 6), "served_model": served,
        }, SESSION["ledger"])

    if status != 200:
        return JSONResponse({"error": err or "provider error", "gateway_seq": seq},
                            status_code=status or 502)
    return JSONResponse(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=18610)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--session-dir", required=True,
                    help="directory for requests/ images/ session.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ledger", default=str(REPO / "reports/api_ledger.json"))
    args = ap.parse_args()
    configure(Path(args.session_dir), args.model, Path(args.ledger))
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
