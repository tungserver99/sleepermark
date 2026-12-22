#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec sleepermark_sd21/work/runtime_env/bin/python -u sleepermark_sd21/final_experiment.py "$@"
