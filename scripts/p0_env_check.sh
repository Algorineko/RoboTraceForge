#!/usr/bin/env bash
# Verify LIBERO-PRO on the specified physical GPU. Supply --skip-services for
# an environment-only diagnostic before the pi0.5 and SAM3 checkpoints exist.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

gpu=1
out="runs/p0-real-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mode=real
args=()
while (( $# )); do
    case "$1" in
        --gpu) gpu=${2:?missing GPU index}; shift 2 ;;
        --gpu=*) gpu=${1#*=}; shift ;;
        --out) out=${2:?missing output directory}; shift 2 ;;
        --out=*) out=${1#*=}; shift ;;
        --skip-services) mode=base; args+=("$1"); shift ;;
        *) args+=("$1"); shift ;;
    esac
done

. scripts/env.sh "$mode"
: "${RPENT_DIR:?set RPENT_DIR in .env}" "${RPENT_ENV:?set RPENT_ENV in .env}"
unset CUDA_VISIBLE_DEVICES
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

if [[ $mode == real ]]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
    if (( free < 20000 )); then
        echo "p0_env_check: full service check needs 20000 MiB free on GPU $gpu (found $free)." >&2
        exit 3
    fi
fi

echo "p0_env_check: GPU $gpu -> $out"
exec "$RPENT_ENV/bin/python" scripts/p0_env_check.py --gpu "$gpu" --out "$out" "${args[@]}"
