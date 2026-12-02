#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]' -r configs/cpu-requirements.lock.txt
git submodule update --init --recursive
