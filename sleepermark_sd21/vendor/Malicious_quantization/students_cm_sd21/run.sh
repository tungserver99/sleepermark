#!/usr/bin/env bash
# Radioactivity of the Structure32 SD3.5 teacher: 12 student flows, fully automatic, no input needed.
#
#   bash run.sh                 full run: 3 students x {full FT, LoRA r4, r16, r32}, 12500 steps each, 1000 test images
#   SMOKE=1 bash run.sh         pipeline check: 20 steps, 16 test images (outputs in work/runs_smoke, metrics_smoke.csv)
#
# Optional env: WORK (default ./work), GPU (default 0), HF_TOKEN (needed once for the gated SD3.5 Medium download;
#   the token must have accepted https://huggingface.co/stabilityai/stable-diffusion-3.5-medium),
#   USE_CURRENT_PYTHON=1 (skip the venv and use python3 as is), PYTHON (interpreter for the venv, default python3).
# Needs: Linux, NVIDIA GPU >= 48 GB (Janus full fine-tuning keeps FP32 weights + AdamW), ~120 GB disk, internet.
# Order: download -> teacher reference -> per student: cache + unadapted null -> its 4 flows. Re-running resumes.
# Results: work/results/metrics.csv (one row per flow + teacher + unadapted students); log: work/run.log
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK="${WORK:-$HERE/work}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error
export DIFFUSERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=0 OMP_NUM_THREADS=8
mkdir -p "$WORK"
LOG="$WORK/run.log"
# HF token: $HF_TOKEN if set, else hf_token.txt next to this script (git-ignored), else an existing `hf auth login`.
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HERE/hf_token.txt" ]; then
  export HF_TOKEN="$(tr -d ' \r\n' < "$HERE/hf_token.txt")"
fi
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

say "==== run.sh bat dau (WORK=$WORK, GPU=$CUDA_VISIBLE_DEVICES, SMOKE=${SMOKE:-0}) ===="
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv | tee -a "$LOG"

# ---------------------------------------------------------------- 1. Python environment (pinned as on the original server)
if [ "${USE_CURRENT_PYTHON:-0}" = 1 ]; then
  PY="${PY_BIN:-$(command -v python3)}"
else
  VENV="$WORK/venv"; PY="$VENV/bin/python"
  if [ ! -x "$PY" ]; then
    say "tao virtualenv $VENV"
    "${PYTHON:-python3}" -m venv "$VENV"
  fi
  if [ ! -f "$VENV/.ready" ]; then
    say "cai thu vien (torch 2.7.1+cu126, diffusers 0.35.1, transformers 4.51.3, peft 0.17.1, accelerate 1.10.1)"
    "$PY" -m pip install -q -U pip wheel 2>&1 | tee -a "$LOG"
    "$PY" -m pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 2>&1 | tee -a "$LOG"
    "$PY" -m pip install -q diffusers==0.35.1 transformers==4.51.3 peft==0.17.1 accelerate==1.10.1 "huggingface_hub>=0.30,<1.0" \
      safetensors sentencepiece protobuf lpips pillow numpy timm einops attrdict ftfy beautifulsoup4 2>&1 | tee -a "$LOG"
    "$PY" -c "import torch,diffusers,transformers,peft;assert torch.cuda.is_available(),'CUDA not available';print('env ok',torch.__version__,diffusers.__version__,transformers.__version__,peft.__version__)" | tee -a "$LOG"
    touch "$VENV/.ready"
  fi
fi

# ---------------------------------------------------------------- 2. data + checkpoints (automatic, pinned, verified)
say "==== tai du lieu va checkpoint ===="
"$PY" -u "$HERE/code/setup_assets.py" 2>&1 | tee -a "$LOG"

# ---------------------------------------------------------------- 3. the 12 flows, one after another
say "==== chay 12 luong ===="
cd "$HERE/code"
"$PY" -u flows.py 2>&1 | tee -a "$LOG"
say "==== run.sh xong. Ket qua: $WORK/results/ ===="
