#!/usr/bin/env bash
set -euo pipefail
folder=$1
exec 9>"$folder/run.lock"
if ! flock -n 9; then exit 0; fi
if [[ ! -f "$folder/manifest.json" ]]; then
  bash tests/run_vta_tracks.sh tests/b1_pure265.py "$folder" setup > "$folder/setup.log" 2>&1
fi
if [[ ! -f "$folder/multi/B1/done.json" ]] && [[ ! -f "$folder/train_done.json" ]]; then
  CUDA_VISIBLE_DEVICES=0,1 bash tests/run_vta_tracks.sh tests/b1_pure265.py "$folder" train > "$folder/train_$(date +%s).log" 2>&1
fi
if [[ -f "$folder/multi/B1/pause.request" ]]; then exit 0; fi
if [[ ! -f "$folder/train_done.json" ]]; then exit 1; fi
pids=()
for i in 0 1; do
  seeds=(271 409)
  CUDA_VISIBLE_DEVICES="$((2*i)),$((2*i+1))" bash tests/run_vta_tracks.sh tests/b1_pure265.py "$folder" seed --value "${seeds[$i]}" > "$folder/seed_${seeds[$i]}_$(date +%s).log" 2>&1 &
  pids+=($!)
done
CUDA_VISIBLE_DEVICES=4,5 bash tests/run_vta_tracks.sh tests/b1_pure265.py "$folder" closed --value 14 > "$folder/closed_14_$(date +%s).log" 2>&1 &
pids+=($!)
CUDA_VISIBLE_DEVICES=6,7 bash tests/run_vta_tracks.sh tests/b1_pure265.py "$folder" closed --value 22 > "$folder/closed_22_$(date +%s).log" 2>&1 &
pids+=($!)
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if ((rc)); then exit "$rc"; fi
CUDA_VISIBLE_DEVICES=0,1 bash tests/run_vta_tracks.sh tests/b1_pure265.py "$folder" closed --value 43 > "$folder/closed_43_$(date +%s).log" 2>&1
bash tests/run_vta_tracks.sh tests/report_b1_pure265.py "$folder"
