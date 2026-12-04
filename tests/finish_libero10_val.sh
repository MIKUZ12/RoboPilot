#!/usr/bin/env bash
set -euo pipefail

run=$1
cards=$2
exec 9>"$run/run.lock"
flock -n 9
trap 'status=$?; printf "%s\n" "$status" > "$run/exit_status"; exit "$status"' EXIT

test -f "$run/expert_replay.json"
gpu() {
  local mode=$1
  local settings=("CUDA_VISIBLE_DEVICES=$cards" "MUJOCO_EGL_DEVICE_ID=${cards%%,*}")
  env "${settings[@]}" bash tests/run_vta_tracks.sh tests/run_libero10_val.py "$run" "$mode" >> "$run/$mode.log" 2>&1
}
cpu() {
  CUDA_VISIBLE_DEVICES='' bash tests/run_vta_tracks.sh "$@"
}
cpu tests/run_libero10_val.py "$run" replay-book >> "$run/book_reuse.log" 2>&1
if [[ ! -e "$run/counterfactual_done" ]]; then
  gpu counterfactual
  touch "$run/counterfactual_done"
fi
if [[ ! -e "$run/full_done" ]]; then
  gpu full
  touch "$run/full_done"
fi
if [[ ! -e "$run/zero_manifest.json" ]]; then
  cpu tests/run_libero10_val.py "$run" select-zero >> "$run/zero_setup.log" 2>&1
fi
if [[ ! -e "$run/zero_done" ]]; then
  gpu zero
  touch "$run/zero_done"
fi
cpu tests/report_libero10_val.py "$run" >> "$run/report.log" 2>&1
