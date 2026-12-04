#!/usr/bin/env bash
set -euo pipefail
folder=$1
until [[ -f "$folder/train_done.json" ]]; do
  if [[ -f "$folder/stop_after_error" ]]; then exit 1; fi
  sleep 45
done
exec 9>"$folder/eval.lock"
if ! flock -n 9; then exit 0; fi
if [[ -f "$folder/gate.json" && -f "$folder/cleanup.json" ]]; then exit 0; fi
pids=()
for i in 0 1 2; do
  scale=(1 1.5 2)
  CUDA_VISIBLE_DEVICES=$((2*i)) bash tests/run_vta_tracks.sh tests/eval_b1_mixed.py "$folder" sweep --scale "${scale[$i]}" > "$folder/sweep_${scale[$i]}_$(date +%s).log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if ((rc)); then exit "$rc"; fi
if [[ ! -f "$folder/cfg_selection.json" ]]; then
  bash tests/run_vta_tracks.sh tests/eval_b1_mixed.py "$folder" choose > "$folder/cfg_selection.log" 2>&1
fi
pids=()
for i in 0 1 2; do
  demos=(14 22 43)
  CUDA_VISIBLE_DEVICES=$((2*i)) bash tests/run_vta_tracks.sh tests/eval_b1_mixed.py "$folder" closed --demo "${demos[$i]}" > "$folder/closed_${demos[$i]}_$(date +%s).log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if ((rc)); then exit "$rc"; fi
bash tests/run_vta_tracks.sh tests/report_b1_mixed.py "$folder"
