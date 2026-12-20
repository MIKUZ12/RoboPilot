#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
export PYTHONUNBUFFERED=1 MKL_NUM_THREADS=1
r=robopilot_cf37/reports
pids=()
node=$1
trap 'touch "$r/fail-$node"' ERR
for gpu in $(seq 0 $(($2-1))); do
  rank=$(($node+gpu))
  CUDA_VISIBLE_DEVICES=$((gpu+${GPU_OFFSET:-0})) python -m robopilot_cf37.encode "$rank" "$3" >"$r/vae-$rank.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
touch "$r/done-$node"
