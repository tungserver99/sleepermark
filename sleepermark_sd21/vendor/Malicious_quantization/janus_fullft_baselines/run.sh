#!/usr/bin/env bash
# usage: run.sh serum | run.sh grow   (a later call waits for the earlier one: strictly sequential on one GPU)
# per method: scorer parity -> Janus full fine-tuning 12500 steps -> generation -> native scoring. Resumable.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
cd /var/lib/janus_baselines_fullft
exec /var/lib/vllm/env/bin/python -u code/job.py queue "$@"
