#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
r=robopilot_cf37/reports
trap 'touch "$r/mask-failure$1"' ERR
pids=()
for rank in 0 1; do
 CUDA_VISIBLE_DEVICES=$((6+rank)) python -u -m robopilot_cf37.masks "$rank" 2 "$1" >"$r/segment-$1-$rank.log" 2>&1 &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
touch "$r/mask-done$1"
