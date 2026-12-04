#!/usr/bin/env bash
set -euo pipefail

run=$1
trainer=${2:-}
exec 9>"$run/post.lock"
flock -n 9
trap 'status=$?; printf "%s\n" "$status" > "$run/post_exit"; exit "$status"' EXIT

while [[ -n "$trainer" ]] && kill -0 "$trainer" 2>/dev/null; do
  sleep 45
done
test -f "$run/train_done.json"

run_eval() {
  local cards=$1
  local mode=$2
  shift 2
  local label="$mode${1:+_$1}"
  if [[ -f "$run/${label}_done" ]]; then return; fi
  local extra=()
  if [[ "$mode" == closed ]]; then extra=(--demo "$1"); fi
  local env_args=("CUDA_VISIBLE_DEVICES=$cards" "MUJOCO_EGL_DEVICE_ID=${cards%%,*}")
  env "${env_args[@]}" bash tests/run_vta_tracks.sh tests/b1_stage2.py "$run" "$mode" "${extra[@]}" > "$run/${label}.log" 2>&1
  touch "$run/${label}_done"
}

first_pair=${B1_STAGE2_FIRST_PAIR:-2,4}
second_pair=${B1_STAGE2_SECOND_PAIR:-5,1}
if [[ "$first_pair" == "$second_pair" ]]; then
  run_eval "$first_pair" closed 14
  run_eval "$first_pair" closed 22
  run_eval "$first_pair" seeds
  run_eval "$first_pair" closed 43
else
  (
    run_eval "$first_pair" closed 14
    run_eval "$first_pair" closed 22
  ) &
  first=$!
  (
    run_eval "$second_pair" seeds
    run_eval "$second_pair" closed 43
  ) &
  second=$!
  status=0
  wait "$first" || status=1
  wait "$second" || status=1
  test "$status" -eq 0
fi

CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 bash tests/run_vta_tracks.sh tests/report_b1_stage2.py "$run" > "$run/report.log" 2>&1
