#!/usr/bin/env bash
# teacher images -> source run -> SD1.4 r4 campaign (old code) -> Janus r4 job (old functions). Every stage resumes.
set -euo pipefail
B=/var/lib/structure32_twophase_students
PY=/var/lib/vllm/env/bin/python
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
export HF_HOME=$B/runtime/huggingface TORCH_HOME=$B/runtime/torch PYTHONPATH=$B/code:/var/lib/vllm/harness
step() { echo "[$(date -u +%FT%TZ)] $*"; }
step wait_teacher_images
while [ ! -f $B/sources/teacher_images_done.json ]; do
  pgrep -f "^/var/lib/vllm/env/bin/python teacher_images.py" >/dev/null || { echo "teacher image job stopped without finishing"; exit 1; }
  sleep 60
done
step prepare_sources; cd $B/code && $PY prepare_sources.py
step sd14
Q=$B/sd14/student12500/runs/structure32_twophase_rank4_student12500_seed0
if [ ! -f $Q/status.json ] || ! grep -q '"completed"' $Q/status.json; then
  (cd $B/sd14 && bash run.sh validate_launch.py)
  sleep 30
  while ! grep -q '"completed"\|"failed"' $Q/status.json; do sleep 60; done
  grep -q '"completed"' $Q/status.json || { echo "SD1.4 campaign failed"; cat $Q/status.json; exit 1; }
fi
step janus; cd $B/code && $PY janus_job.py
step DONE
