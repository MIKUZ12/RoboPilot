#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
d=robopilot_rt37_shared
trap 'echo $? > "$d/logs/release_probe.exit"' EXIT
export CUDA_VISIBLE_DEVICES=7 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
python -m robopilot_rt37_shared.release_probe > "$d/logs/release_probe.log" 2>&1
