#!/usr/bin/env bash
set -euo pipefail
folder=$1
shift
oracle_pids=("$@")
cards=(1 3 5)
for worker in 0 1 2; do
  if [[ -n "${oracle_pids[$worker]:-}" ]]; then
    while [[ -d "/proc/${oracle_pids[$worker]}" ]] && ! [[ -f "$folder/oracle_shard$worker.json" ]]; do sleep 20; done
  fi
  if [[ ! -f "$folder/oracle_shard$worker.json" ]]; then
    CUDA_VISIBLE_DEVICES="${cards[$worker]}" bash tests/run_vta_tracks.sh tests/build_b1_mixed_data.py "$folder" oracle --rank "$worker" > "$folder/oracle_retry_$worker.log" 2>&1
  fi
done
if [[ ! -f "$folder/manifest.json" ]]; then
  bash tests/run_vta_tracks.sh tests/build_b1_mixed_data.py "$folder" merge > "$folder/merge.log" 2>&1
fi
if [[ ! -f "$folder/train_done.json" ]]; then
  CUDA_VISIBLE_DEVICES=0,2,4,6,1 bash tests/run_vta_tracks.sh -m torch.distributed.run --standalone --nproc_per_node=4 tests/run_b1_mixed.py "$folder" --steps 3000 > "$folder/train_$(date +%s).log" 2>&1
fi
if [[ -f "$folder/pause.request" ]]; then exit 0; fi
bash tests/finish_b1_mixed.sh "$folder"
