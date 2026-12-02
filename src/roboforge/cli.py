"""Discover available teachers or run one recorded RPent validation episode."""
import argparse
import json
import urllib.request

BASE_URL = "https://api.qnaigc.com/v1"


def qwen_candidates(payload):
    return sorted(row["id"] for row in payload["data"]
                  if "qwen3.8" in row.get("id", "").lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list public teacher models")
    episode = commands.add_parser("episode", help="run a single paid pilot validation episode")
    episode.add_argument("--gpu", required=True, type=int)
    episode.add_argument("--init-id", required=True, type=int)
    args = parser.parse_args()
    if args.command == "episode":
        return teacher_episode(args.gpu, args.init_id)
    # Fixed provider endpoint prevents accidentally forwarding keys to arbitrary hosts.
    with urllib.request.urlopen(BASE_URL + "/models", timeout=30) as response:
        print(json.dumps(qwen_candidates(json.load(response)), indent=2))


def teacher_episode(gpu, init_id):
    import time
    from fastapi import HTTPException
    from roboforge.dashboard import ops
    from roboforge.dashboard.app import _pilot_val_inits

    task, _ = _pilot_val_inits()
    try:
        state = ops.run_teacher_episode(task, init_id, gpu)
    except HTTPException as error:
        raise SystemExit(error.detail) from error
    print(state["run_dir"], flush=True)
    try:
        while ops.STATE.snapshot()["running"]:
            time.sleep(1)
    except KeyboardInterrupt:
        if ops.STATE.snapshot()["running"]:
            ops.stop_op()
            while ops.STATE.snapshot()["running"]:
                time.sleep(1)
        return 130
    state = ops.op_status()
    report = state.get("eval_report") or {}
    capture = state.get("gateway") or {}
    refused = state.get("provider_refused", False)
    print(json.dumps({"run_dir": state["run_dir"], "eval": report, "capture": capture,
                      "provider_refused": refused}, indent=2))
    if state["returncode"] or refused or report.get("valid") != 1 or not capture.get("successful_responses"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
