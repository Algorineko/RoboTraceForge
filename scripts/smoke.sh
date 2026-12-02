#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--mode" || "${2:-}" != "cpu" || "$#" != 2 ]]; then
  echo 'Usage: bash scripts/smoke.sh --mode cpu (real simulator is not configured)' >&2
  exit 2
fi
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
# Fail before launch if another run owns either fixed upstream port.
.venv/bin/python - <<'CHECK'
import socket
for port in (18290, 18291):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit(f"CPU smoke port {port} is occupied")
CHECK
root="$PWD"
run_id="cpu-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "runs/$run_id"
cd third_party/AgenticRoboRL
"$root/.venv/bin/python" rl/local_ctl.py train --config harnesses/minimal/harness.yaml \
  --run-dir "$root/runs/$run_id" --weights w0 --rounds 2 --groups 6 \
  > "$root/runs/$run_id/controller.log" 2>&1
"$root/.venv/bin/python" -m pytest -q tests > "$root/runs/$run_id/pytest.log" 2>&1
printf 'CPU MOCK ONLY: %s\n' "$run_id"
