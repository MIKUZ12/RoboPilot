#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
export MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
m=robopilot_rt37_shared/logs
status=0
pids=()
for i in {0..7};do
 CUDA_VISIBLE_DEVICES=$i python -m robopilot_rt37_shared.events $i 8 >"$m/sam-$i.log" 2>&1 & pids+=($!)
done
for i in "${pids[@]}";do wait "$i" || status=1;done
echo $status > "$m/annotations.exit"
exit $status
