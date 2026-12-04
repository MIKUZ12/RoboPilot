#!/usr/bin/env bash
set -euo pipefail

run=$1
legacy_pid=$2
archive=$(cat "$run/archive_path")
exec 9>"$run/parallel.lock"
flock -n 9
trap 'status=$?; printf "%s\n" "$status" > "$run/parallel_exit"; exit "$status"' EXIT

gpu() {
  local card=$1
  local mode=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$card" MUJOCO_EGL_DEVICE_ID="$card" bash tests/run_vta_tracks.sh tests/run_libero10_val.py "$run" "$mode" "$@" > "$run/${mode}_gpu${card}.log" 2>&1
}

gpu 3 full --tasks 3 7 &
pids=("$!")
gpu 5 full --tasks 1 6 &
pids+=("$!")
gpu 6 full --tasks 2 5 &
pids+=("$!")
gpu 7 full --tasks 4 8 &
pids+=("$!")

# Finish Task 0 on the original worker. Stop at its committed task boundary
# before it duplicates the disjoint work assigned to GPU 5.
shopt -s nullglob
while kill -0 "$legacy_pid" 2>/dev/null; do
  finished=("$run"/tracked/*/task0/demo*/metrics.json)
  if [[ "${#finished[@]}" -eq 6 ]]; then
    kill -TERM "$legacy_pid" 2>/dev/null || true
    break
  fi
  sleep 10
done
while kill -0 "$legacy_pid" 2>/dev/null; do sleep 5; done
finished=("$run"/tracked/*/task0/demo*/metrics.json)
if [[ "${#finished[@]}" -ne 6 ]]; then
  gpu 2 full --tasks 0
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
test "$status" -eq 0
touch "$run/full_done"

CUDA_VISIBLE_DEVICES='' bash tests/run_vta_tracks.sh tests/run_libero10_val.py "$run" select-zero > "$run/zero_setup.log" 2>&1
zero_count=$(/ML-vePFS/novel_rd/jesse/envs/openwam-libero/bin/python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["cases"]))' "$run/zero_manifest.json")
cards=(2 3 5 6 7)
pids=()
for ((i=0; i<zero_count; i++)); do
  gpu "${cards[$i]}" zero --worker "$i" --world "$zero_count" &
  pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
test "$status" -eq 0
touch "$run/zero_done"
CUDA_VISIBLE_DEVICES='' bash tests/run_vta_tracks.sh tests/report_libero10_val.py "$run" > "$run/report.log" 2>&1
cp -a "$run"/. "$archive/"
printf 'ARCHIVED %s\n' "$archive"
