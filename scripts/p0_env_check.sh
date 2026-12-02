#!/bin/bash
# P0 real-environment verification wrapper. Sources .env (real mode), checks the
# target GPU has enough free memory, then runs scripts/p0_env_check.py INSIDE
# RPENT_ENV (the checker needs mujoco/rlinf/torch — never run it in .venv).
#
# Usage: bash scripts/p0_env_check.sh [--gpu 1] [extra args passed to the checker]
set -euo pipefail

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

# shellcheck disable=SC1091
. scripts/env.sh real
# The env/pin servers handle device selection themselves (MUJOCO_EGL_DEVICE_ID +
# per-server CUDA_VISIBLE_DEVICES); a global CVD would fight them.
unset CUDA_VISIBLE_DEVICES

GPU=1
if [ "${1:-}" = "--gpu" ]; then GPU=$2; shift 2; fi

FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | head -1)
if [ "$FREE" -lt 20000 ]; then
    echo "p0_env_check: GPU $GPU has only ${FREE} MiB free (<20000); another job owns it. STOP." >&2
    exit 3
fi

TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT="runs/p0-real-$TS"
mkdir -p "$OUT"
echo "p0_env_check: GPU $GPU (${FREE} MiB free) -> $OUT"
# GPU·h ledger: this smoke reserves ~1 GPU·h (expected 0.2-0.4).
"$RPENT_ENV/bin/python" scripts/p0_env_check.py --gpu "$GPU" --out "$OUT" "$@"
STATUS=$?
echo "p0_env_check: exit=$STATUS (0=PASS 2=PARTIAL 3+=FAIL)"
exit $STATUS
