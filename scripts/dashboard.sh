#!/bin/bash
# Launch the read-only observation dashboard (CPU .venv; no GPU, no paid API).
#   bash scripts/dashboard.sh [--port 18765]
# Then open http://127.0.0.1:18765
set -euo pipefail
REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"
PORT=18765
if [ "${1:-}" = "--port" ]; then PORT=$2; fi
exec .venv/bin/python -m roboforge.dashboard --host 127.0.0.1 --port "$PORT"
