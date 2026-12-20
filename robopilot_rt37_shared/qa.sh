#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
export PYTHONUNBUFFERED=1 MKL_NUM_THREADS=1
r=robopilot_rt37_shared
trap 'echo $? > "$r/logs/qa.exit"' EXIT
pids=()
for i in 0 1 2 3;do
 CUDA_VISIBLE_DEVICES=$i python -m "$r.events" $i 4 --pilot >"$r/logs/qa-$i.log" 2>&1 & pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
python -m "$r.inspect_masks"
