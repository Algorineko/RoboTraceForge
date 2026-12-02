#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
expected=f70d720ea45b8938b191258b38aa227265b177c7
[[ "$(git -C third_party/RPent rev-parse HEAD)" == "$expected" ]] || { echo 'Unexpected RPent revision' >&2; exit 1; }
# Deliberately reject dirty checkouts; never overwrite collaborator changes.
[[ -z "$(git -C third_party/RPent status --porcelain)" ]] || { echo 'RPent must be clean before applying patches' >&2; exit 1; }
for patch in rpent_f70d720.patch rpent_f70d720_concurrency_fix.patch; do
  git -C third_party/RPent apply --check "../AgenticRoboRL/patches/rpent/$patch"
  git -C third_party/RPent apply "../AgenticRoboRL/patches/rpent/$patch"
done
