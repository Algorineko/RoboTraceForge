#!/bin/sh
# RoboTraceForge environment loader. Usage:  . scripts/env.sh [teacher|real]
# Parses .env (strict KEY=VALUE lines, no eval) and exports every key.
# Refuses to continue with unset/invalid keys for the requested mode.
# Prints which keys are set WITHOUT their values (never echo secrets).
set -eu

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE:-$0}")/.." && pwd)
ENV_FILE="$REPO_ROOT/.env"

MODE="${1:-base}"

if [ ! -f "$ENV_FILE" ]; then
    echo "env.sh: $ENV_FILE missing -- copy .env.example to .env and fill it in" >&2
    exit 1
fi

# This machine's shared shell session carries another project's LIBERO_* env
# (LIBERO_CONFIG_PATH points at a directory we must not write). Unset them so
# the pip-installed libero package uses ~/.libero like a fresh machine would.
unset LIBERO_CONFIG_PATH LIBERO_HOME LIBERO_PYTHON

# Strict reader: only KEY=VALUE lines, no shell expansion, no sourcing.
while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
        ''|\#*) continue ;;
        *=*) ;;
        *) echo "env.sh: skipping malformed line: ${line%%=*}" >&2; continue ;;
    esac
    key=${line%%=*}
    val=${line#*=}
    case "$key" in
        *[!A-Za-z0-9_]*|'') echo "env.sh: invalid key name in .env" >&2; exit 1 ;;
    esac
    export "$key=$val"
done < "$ENV_FILE"

check_nonempty() {
    _name=$1
    eval "_val=\${$_name:-}"
    if [ -z "$_val" ]; then
        echo "env.sh [$MODE]: $_name is not set" >&2
        exit 1
    fi
}

check_path_exists() {
    _name=$1
    eval "_val=\${$_name:-}"
    if [ ! -e "$_val" ]; then
        echo "env.sh [$MODE]: $_name=$_val does not exist" >&2
        exit 1
    fi
}

case "$MODE" in
    teacher)
        check_nonempty QINIU_API_KEY
        if [ "$QINIU_API_KEY" = "EMPTY" ]; then
            echo "env.sh [teacher]: QINIU_API_KEY is a placeholder" >&2
            exit 1
        fi
        check_nonempty RTF_ALLOW_PAID_API
        check_nonempty RTF_API_BUDGET_CNY
        if [ "$RTF_ALLOW_PAID_API" != "1" ]; then
            echo "env.sh [teacher]: RTF_ALLOW_PAID_API must be 1 for teacher work" >&2
            exit 1
        fi
        if [ "$RTF_API_BUDGET_CNY" -le 0 ] 2>/dev/null; then
            echo "env.sh [teacher]: RTF_API_BUDGET_CNY must be > 0" >&2
            exit 1
        fi
        ;;
    real)
        check_nonempty RPENT_DIR;    check_path_exists RPENT_DIR
        check_nonempty RPENT_ENV;    check_path_exists RPENT_ENV
        check_nonempty PI05_CHECKPOINT; check_path_exists PI05_CHECKPOINT
        check_nonempty SAM3_CHECKPOINT; check_path_exists SAM3_CHECKPOINT
        ;;
esac

# Summary: names only, never values. Use a plain variable — `set --` here would
# clobber the positional parameters of any script that sources this file.
_keys="QINIU_BASE_URL QINIU_API_KEY QINIU_MODEL RTF_ALLOW_PAID_API RTF_API_BUDGET_CNY \
HF_ENDPOINT CUDA_VISIBLE_DEVICES RPENT_DIR RPENT_ENV PLANNER_ENV TRAIN_ENV \
PI05_CHECKPOINT SAM3_CHECKPOINT"
summary=""
for k in $_keys; do
    eval "_v=\${$k:+set}"
    [ -n "${_v:-}" ] && summary="$summary $k"
done
echo "env.sh [$MODE]: set:${summary:- <none>}"
