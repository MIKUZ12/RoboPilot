#!/usr/bin/env bash
set -eu
root=$1
for phase in single multi; do
  if [[ $phase == multi ]]; then
    bash tests/run_vta_tracks.sh tests/vta_cf_ablation_gate.py "$root" > "$root/gate.log" 2>&1
  fi
  pids=()
  for i in 0 1 2; do
    arm=B$i
    cards=$((2*i)),$((2*i+1))
    CUDA_VISIBLE_DEVICES=$cards bash tests/run_vta_tracks.sh tests/vta_cf_ablation.py "$root" "$phase" "$arm" > "$root/${phase}_${arm}_$(date +%s).log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for job in "${pids[@]}"; do wait "$job" || rc=1; done
  if (( rc )); then exit "$rc"; fi
done
