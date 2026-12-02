#!/bin/bash
# C3: download the real-environment assets into the gitignored checkpoints/.
# Requires RPENT_ENV (modelscope + hf CLI + rpent-liberopro). Sources .env.
#   MODELSCOPE_API_TOKEN is read from ~/.modelscope/token when present
#   (never stored in this repo).
# Stop condition: abort when free disk drops below 5 GiB.
set -euo pipefail

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"
# shellcheck disable=SC1091
. scripts/env.sh base
# env.sh already unsets the other project's LIBERO_* session vars; be explicit for
# the download subprocesses and force all caches onto / (the /data volume is full).
unset LIBERO_CONFIG_PATH LIBERO_HOME LIBERO_PYTHON
export XDG_CACHE_HOME="$HOME/.cache"

RPENT_ENV=${RPENT_ENV:?set RPENT_ENV in .env}
PI05_DIR=${PI05_CHECKPOINT:-$REPO_ROOT/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT}
SAM3_DIR=${SAM3_CHECKPOINT%/*}
SAM3_DIR=${SAM3_DIR:-$REPO_ROOT/checkpoints/sam3}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

check_disk() {
    local free_g
    free_g=$(df -BG / | awk 'NR==2 {print substr($4, 1, length($4)-1)}')
    if [ "$free_g" -lt 5 ]; then
        echo "download_assets: only ${free_g}G free (<5G). STOP." >&2
        exit 3
    fi
    echo "disk: ${free_g}G free"
}

check_disk
mkdir -p checkpoints "$SAM3_DIR"

# /data is 100% full and XDG_CACHE_HOME points there globally; force all download
# caches onto / so modelscope/hf never touch /data.
export XDG_CACHE_HOME="$HOME/.cache"
export PIP_CACHE_DIR="$HOME/.cache/pip"
export MODELSCOPE_CACHE="$HOME/.cache/modelscope"
export HF_HOME="$HOME/.cache/huggingface"
mkdir -p "$MODELSCOPE_CACHE" "$HF_HOME"

# --- sam3.pt (HF-gated; ModelScope mirror documented in RPent README) -------
if [ ! -f "$SAM3_DIR/sam3.pt" ]; then
    if [ -f "$HOME/.modelscope/token" ]; then
        export MODELSCOPE_API_TOKEN=$(cat "$HOME/.modelscope/token")
    fi
    echo "== sam3.pt via modelscope =="
    "$RPENT_ENV/bin/modelscope" download facebook/sam3 --local-dir "$SAM3_DIR"
else
    echo "sam3.pt present, skipping"
fi

# --- pi0.5 LIBERO executor checkpoint (exclude optimizer.pt per RPent README)
if [ ! -d "$PI05_DIR" ] || [ -z "$(ls -A "$PI05_DIR" 2>/dev/null)" ]; then
    echo "== RLinf-Pi05-LIBERO-130-fullshot-SFT via hf (endpoint: $HF_ENDPOINT) =="
    "$RPENT_ENV/bin/hf" download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
        --exclude "optimizer.pt" --local-dir "$PI05_DIR"
else
    echo "pi05 checkpoint present, skipping"
fi

# --- LIBERO-PRO simulator assets --------------------------------------------
echo "== liberopro assets =="
"$RPENT_ENV/bin/liberopro-download-assets" --skip-existing || {
    echo "retrying with clean env (HF 429 rate limits are common)"
    sleep 120
    env -u LIBERO_CONFIG_PATH -u LIBERO_HOME -u LIBERO_PYTHON \
        XDG_CACHE_HOME="$HOME/.cache" HF_HOME="$HOME/.cache/huggingface" \
        "$RPENT_ENV/bin/liberopro-download-assets" --skip-existing
}
# RLinf/LIBERO-PRO-assets lacks the BASE scene XMLs (libero_tabletop_base_style.xml
# etc.); they live in RLinf/LIBERO-assets. Copy the 13 scenes/*.xml across.
"$RPENT_ENV/bin/python" - <<'PY'
import glob, os, shutil, site
from huggingface_hub import snapshot_download
snap = snapshot_download("RLinf/LIBERO-assets", repo_type="dataset", allow_patterns=["scenes/*.xml"])
roots = [p for p in site.getsitepackages() if p.endswith("site-packages")]
dst = None
for root in roots:
    c = os.path.join(root, "liberopro", "liberopro", "assets", "scenes")
    if os.path.isdir(c):
        dst = c
        break
assert dst, "liberopro assets scenes dir not found"
n = 0
for f in sorted(glob.glob(os.path.join(snap, "scenes", "*.xml"))):
    d = os.path.join(dst, os.path.basename(f))
    if not os.path.exists(d):
        shutil.copy(f, d); n += 1
print(f"copied {n} base scene XMLs into {dst}")
PY

check_disk
echo "== post-install fixes =="
# (1) sam3 0.1.4 misses its CLIP BPE vocab; github needs the tunnel proxy.
BPE=$("$RPENT_ENV/bin/python" - <<'PY'
import glob, os
import sam3
cand = glob.glob(os.path.join(os.path.dirname(os.path.dirname(sam3.__file__)), "**", "bpe_simple_vocab_16e6.txt.gz"), recursive=True)
print(cand[0] if cand else "")
PY
)
if [ -z "$BPE" ] || [ ! -f "$BPE" ]; then
    BPE_DIR=$("$RPENT_ENV/bin/python" -c "import sam3, os; print(os.path.join(os.path.dirname(os.path.dirname(sam3.__file__)), 'assets'))")
    mkdir -p "$BPE_DIR"
    if curl -m 20 -fsSL -o "$BPE_DIR/bpe_simple_vocab_16e6.txt.gz" \
        https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz; then
        echo "BPE vocab downloaded (direct)"
    else
        echo "BPE vocab via tunnel proxy 17890"
        curl -x http://127.0.0.1:17890 -m 60 -fsSL -o "$BPE_DIR/bpe_simple_vocab_16e6.txt.gz" \
            https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz
    fi
    BPE="$BPE_DIR/bpe_simple_vocab_16e6.txt.gz"
fi
ls -la "$BPE"

# (2) liberopro floor-mounted robots crash robosuite 1.5.2 (NullMount); a
# reinstall of the RPent extras silently undoes this — rerun after installs.
# Locate the robots dir by path (no import: importing liberopro triggers its
# config lock which can hit another project's LIBERO_CONFIG_PATH).
"$RPENT_ENV/bin/python" - <<'PY'
import glob, os, re, sys, site
roots = [p for p in site.getsitepackages() if p.endswith("site-packages")]
d = None
for root in roots:
    cands = glob.glob(os.path.join(root, "liberopro", "liberopro", "envs", "robots"))
    if cands:
        d = cands[0]
        break
assert d, "liberopro envs/robots dir not found"
n = 0
for f in sorted(glob.glob(os.path.join(d, "*.py"))):
    src = open(f).read()
    new = re.sub(r"(def default_base\(self\):\s*\n\s*return )None\b", r'\1"NullMount"', src)
    if new != src:
        open(f, "w").write(new)
        print("patched:", os.path.basename(f)); n += 1
print("NullMount fix applied to", n, "file(s)")
PY

echo "download_assets: DONE"
