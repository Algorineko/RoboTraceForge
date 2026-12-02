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
import base64
import binascii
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
from roboforge.collection.gateway_records import write_attempt, write_turn
from roboforge.collection.storage import write_json

PROVIDER_BASE = "https://api.qnaigc.com/v1"   # fixed: the key must not be redirectable
DEFAULT_MODEL = "qwen/qwen3.8-flash-next"
DATA_URL_RE = re.compile(r"data:image/(png|jpe?g|webp);base64,([A-Za-z0-9+/=]+)")
IMG_EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp"}

app = FastAPI(title="RoboTraceForge collection gateway", docs_url=None, redoc_url=None)

SESSION: dict = {}


def configure(session_dir: Path | None, model: str, ledger_path: Path, *, episode_dir: Path | None = None) -> None:
    if session_dir is None and episode_dir is None:
        raise ValueError("a session directory or episode directory is required")
    SESSION["episode"] = Path(episode_dir) if episode_dir is not None else None
    SESSION["dir"] = Path(episode_dir) / "gateway" if episode_dir is not None else Path(session_dir)
    SESSION["dir"].mkdir(parents=True, exist_ok=True)
    (SESSION["dir"] / "images").mkdir(exist_ok=True)
    (SESSION["dir"] / "requests").mkdir(exist_ok=True)
    SESSION["model"] = model
    SESSION["ledger"] = Path(ledger_path)
    existing = SESSION["dir"].joinpath("requests").glob("*_request.json")
    SESSION["seq"] = 1 + max((int(p.name.split("_")[0]) for p in existing
                              if p.name.split("_")[0].isdigit()), default=-1)
    if episode_dir is not None:
        turns = SESSION["episode"] / "turns"
        turns.mkdir(parents=True, exist_ok=True)
        (SESSION["episode"] / "attempts").mkdir(exist_ok=True)
        previous = (p.stem.removeprefix("turn_") for p in turns.glob("turn_*.json"))
        SESSION["next_turn"] = 1 + max((int(index) for index in previous if index.isdigit()), default=-1)
    SESSION.pop("_dotenv", None)


def _reserve_request() -> int:
    while True:
        seq = SESSION["seq"]
        SESSION["seq"] += 1
        path = SESSION["dir"] / "requests" / f"{seq:04d}_request.json"
        try:
            path.touch(exist_ok=False)
            return seq
        except FileExistsError:
            continue


def _dotenv() -> dict:
    """Parse .env once (strict KEY=VALUE, no eval) for gate + key resolution."""
    if SESSION.get("_dotenv") is None:
        vals = {}
        dotenv = REPO / ".env"
        if dotenv.exists():
            for line in dotenv.read_text(encoding="utf-8").splitlines():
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
                    image_url = part.get("image_url")
                    url = image_url.get("url") if isinstance(image_url, dict) else None
                    m = DATA_URL_RE.fullmatch(url) if isinstance(url, str) else None
                    if m:
                        ext, b64 = IMG_EXT[m.group(1)], m.group(2)
                        try:
                            raw = base64.b64decode(b64, validate=True)
                        except binascii.Error as exc:
                            raise HTTPException(400, "invalid base64 image data") from exc
                        name = f"{seq:04d}_m{mi}_p{pi}.{ext}"
                        (SESSION["dir"] / "images" / name).write_bytes(raw)
                        ref = f"images/{name}"
                        refs.append(ref)
                        new_parts.append({"type": "image_ref", "path": ref,
                                          "sha1": hashlib.sha1(raw).hexdigest(),
                                          "bytes": len(raw),
                                          "media_type": f"image/{m.group(1)}",
                                          **({"detail": part["image_url"]["detail"]}
                                             if "detail" in part["image_url"] else {})})
                        continue
                    raise HTTPException(400, "collection requires embedded PNG, JPEG or WebP images")
                new_parts.append(part)
            out.append({**msg, "content": new_parts})
        else:
            out.append(msg)
    return out, refs


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Provider traffic goes directly to the configured TLS endpoint. In particular
# neither environment proxy settings nor redirects can select another receiver.
_provider = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _provider_post(payload: dict, api_key: str, timeout_s: float = 300.0,
                   retries: int = 6, backoff_s: float = 30.0, *, on_retry=None):
    """Forward one completion; retry 429 with backoff (the provider enforces RPM
    limits; 429 responses carry no usage so retries cost nothing). 429s are
    transparent to the planner — it just sees a slower reply."""
    t0 = time.time()
    last = (None, None, None, 0.0)
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            PROVIDER_BASE + "/chat/completions",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with _provider.open(req, timeout=timeout_s) as resp:
                body = resp.read().decode()
                return resp.status, json.loads(body), None, round(time.time() - t0, 3)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:4000]
            last = (e.code, None, body.replace(api_key, "[redacted]"), round(time.time() - t0, 3))
            if e.code == 429 and attempt < retries:
                wait = backoff_s * (attempt + 1)
                if on_retry is not None:
                    on_retry(attempt + 1, e.code, last[2], wait)
                print(f"[gateway] 429 rate limited; retry {attempt + 2}/{retries + 1} "
                      f"after {wait:.0f}s", flush=True)
                time.sleep(wait)
                continue
            return last
        except Exception as e:  # noqa: BLE001
            return None, None, f"{type(e).__name__}: {e}", round(time.time() - t0, 3)
    return last


@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"object": "model", "id": SESSION["model"]}]}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    episode = SESSION.get("episode")
    seq = _reserve_request() if episode is not None else None
    try:
        try:
            payload = await request.json()
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "invalid chat request JSON") from exc
        return _complete(payload, seq)
    except HTTPException as exc:
        if episode is not None:
            request_path = SESSION["dir"] / "requests" / f"{seq:04d}_request.json"
            if not request_path.stat().st_size:
                write_json(request_path, {"forwarded": False, "capture": "rejected before request validation"})
            response_path = request_path.with_name(f"{seq:04d}_response.json")
            write_json(response_path, {"http_status": exc.status_code, "error": exc.detail, "forwarded": False,
                                       "cost_cny": 0.0, "cost_basis": "rejected"})
            write_attempt(episode, seq, 0, exc.status_code, str(exc.detail), forwarded=False,
                          response_path=response_path.relative_to(episode).as_posix())
            _append_manifest({
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "seq": seq,
                "turn_index": None, "http_status": exc.status_code, "ok": False, "forwarded": False,
                "model": SESSION["model"], "cost_cny": 0.0, "cost_basis": "rejected",
                "request_path": request_path.relative_to(SESSION["dir"]).as_posix(),
                "response_path": response_path.relative_to(SESSION["dir"]).as_posix(),
            })
        raise


def _append_manifest(line: dict) -> None:
    with (SESSION["dir"] / "session.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(line, ensure_ascii=False) + "\n")


def _complete(payload, seq):
    episode = SESSION.get("episode")
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise HTTPException(400, "expected a chat completion with a messages list")
    if not all(isinstance(message, dict) for message in payload["messages"]):
        raise HTTPException(400, "messages must contain JSON objects")
    if payload.get("stream"):
        raise HTTPException(400, "streaming is not supported by the collection gateway "
                                 "(the RPent api planner requests non-streaming completions)")

    # --- cost gate: reserve this call's worst case before spending -------------
    model = payload.get("model") or SESSION["model"]
    if model != SESSION["model"]:
        raise HTTPException(400, "model must match the configured collection teacher")
    # OpenAI-compatible clients may use the newer name; Qiniu's validated
    # parameter is max_tokens. Budget and forward the same single limit.
    if "max_completion_tokens" in payload:
        alias = payload.pop("max_completion_tokens")
        if "max_tokens" in payload and payload["max_tokens"] != alias:
            raise HTTPException(400, "conflicting output token limits")
        payload["max_tokens"] = alias
    max_tokens = payload.get("max_tokens", 1024)
    if type(max_tokens) is not int or max_tokens <= 0:
        raise HTTPException(400, "max_tokens must be a positive integer")
    # Qwen vision uses at most 16,384 visual tokens per still image.
    # The base64 transport bytes are not text input to the tokenizer.
    input_bound = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    for message in payload["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    image_url = part.get("image_url")
                    url = image_url.get("url") if isinstance(image_url, dict) else None
                    if isinstance(url, str):
                        input_bound += 16_384 - len(url.encode("utf-8"))
    planned = api_gate.worst_case_probe_cost_cny(max_tokens_per_probe=max_tokens, n_probes=1,
                                                 in_tokens_per_probe=min(1_048_576, max(2000, input_bound)))
    gate = api_gate.gate_status(env=_gate_env(), ledger_path=SESSION["ledger"],
                                teacher_cfg=api_gate.load_teacher_config(REPO / "configs/teacher.yaml"),
                                planned_cost_cny=planned)
    if not gate.ok and episode is None:
        raise HTTPException(402, "cost gate refused: " + "; ".join(gate.reasons))

    req_dir = SESSION["dir"] / "requests"
    if seq is None:
        seq = _reserve_request()
    req_path = req_dir / f"{seq:04d}_request.json"

    messages, image_refs = _strip_images(payload.get("messages", []), seq)
    tools_sha = hashlib.sha256(json.dumps(payload.get("tools", []), sort_keys=True)
                               .encode()).hexdigest()[:16] if payload.get("tools") else None

    forward = {**payload, "model": model, "max_tokens": max_tokens}
    req_record = {
        "model": model, "messages": messages,
        "tools": payload.get("tools"), "tool_choice": payload.get("tool_choice"),
        "sampling": {k: v for k, v in forward.items()
                     if k not in ("model", "messages", "tools", "tool_choice")},
        "image_count": len(image_refs),
    }
    write_json(req_path, req_record)
    if not gate.ok:
        raise HTTPException(402, "cost gate refused: " + "; ".join(gate.reasons))
    provider_attempt = 1

    def on_retry(attempt, status, error, delay):
        nonlocal provider_attempt
        write_attempt(episode, seq, attempt, status, error, forwarded=True, will_retry=True, backoff_s=delay)
        provider_attempt = attempt + 1

    retry_options = {"on_retry": on_retry} if episode is not None else {}
    status, data, err, latency = _provider_post(forward, _api_key(), **retry_options)

    body = data if isinstance(data, dict) else {}
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    has_usage = all(isinstance(usage.get(k), int) and usage[k] >= 0
                    for k in ("prompt_tokens", "completion_tokens"))
    if has_usage:
        cost, cost_basis = api_gate.estimate_cny(usage), "provider_usage"
    elif status == 200 or status is None or status >= 500:
        cost, cost_basis = planned, "reserved_usage_unknown"
    else:
        cost, cost_basis = 0.0, "rejected"
    served = body.get("model")
    choices = body.get("choices")
    first_choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first_choice.get("message")
    finish = first_choice.get("finish_reason")
    provider_status = status
    if (episode is not None and status == 200
            and (not isinstance(message, dict) or not message or message.get("role", "assistant") != "assistant")):
        err = "provider response has no assistant message"
        status = 502
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    # Account for a forwarded call before writing its potentially large trace.
    if cost_basis != "rejected":
        api_gate.append_ledger({
            "ts": timestamp, "model": model, "probe": f"gateway:{SESSION['dir'].name}", "seq": seq,
            "http_status": provider_status, "ok": provider_status == 200,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost_cny": round(cost, 6), "cost_basis": cost_basis, "served_model": served,
        }, SESSION["ledger"])

    resp_record = {"http_status": status, "provider_http_status": provider_status, "error": err,
                   "message": message,
                   "usage": usage, "cost_cny": round(cost, 6), "cost_basis": cost_basis,
                   "served_model": served, "finish_reason": finish, "provider_response": data}
    resp_path = req_dir / f"{seq:04d}_response.json"
    write_json(resp_path, resp_record)

    manifest_line = {
        "ts": timestamp,
        "seq": seq, "turn_index": seq, "model": model, "served_model": served,
        "http_status": status, "ok": status == 200,
        "latency_s": latency,
        "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                  "completion_tokens": usage.get("completion_tokens")},
        "cost_cny": round(cost, 6), "cost_basis": cost_basis,
        "request_path": req_path.relative_to(SESSION["dir"]).as_posix(),
        "response_path": resp_path.relative_to(SESSION["dir"]).as_posix(),
        "image_refs": image_refs,
        "tools_sha256": tools_sha,
        "finish_reason": finish,
        "has_tool_calls": bool(isinstance(message, dict) and message.get("tool_calls")),
    }
    if episode is not None:
        manifest_line["forwarded"] = True
        manifest_line["provider_attempts"] = provider_attempt
        manifest_line["turn_index"] = None
        if status == 200:
            turn_index = SESSION["next_turn"]
            write_turn(episode, turn_index, manifest_line, message, messages)
            manifest_line["turn_index"] = turn_index
            SESSION["next_turn"] += 1
        else:
            write_attempt(episode, seq, provider_attempt, status, err or "provider error", forwarded=True,
                          response_path=resp_path.relative_to(episode).as_posix())
    _append_manifest(manifest_line)

    if status != 200:
        error_status = status if status and 400 <= status < 600 else 502
        return JSONResponse({"error": {"message": err or "provider error"}, "gateway_seq": seq},
                            status_code=error_status)
    return JSONResponse(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=18610)
    ap.add_argument("--host", choices=("127.0.0.1", "::1", "localhost"), default="127.0.0.1")
    destination = ap.add_mutually_exclusive_group(required=True)
    destination.add_argument("--session-dir", type=Path, help="directory for raw gateway capture")
    destination.add_argument("--episode-dir", type=Path, help="episode with gateway/, turns/ and attempts/")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ledger", default=str(REPO / "reports/api_ledger.json"))
    args = ap.parse_args()
    configure(args.session_dir, args.model, Path(args.ledger), episode_dir=args.episode_dir)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
