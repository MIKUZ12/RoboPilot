#!/usr/bin/env bash
set -euo pipefail
folder=$1
exec 9>"$folder/run.lock"
if ! flock -n 9; then exit 0; fi
gpu_pair() {
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0>=34000 {printf "%d %d %d\n",$1,$2,$3}' |
    sort -k3,3n -k2,2nr | head -2 | awk '{print $1}' | paste -sd, -
}
pick() {
  while true; do
    local pair
    pair=$(gpu_pair)
    if [[ "$pair" == *,* ]]; then printf '%s\n' "$pair"; return; fi
    sleep 45
  done
}
if [[ ! -f "$folder/manifest.json" ]]; then
  bash tests/run_vta_tracks.sh tests/b1_mlp265.py "$folder" setup > "$folder/setup.log" 2>&1
fi
if [[ ! -f "$folder/startup.json" ]]; then
  cards=$(pick)
  echo "startup GPUs $cards"
  CUDA_VISIBLE_DEVICES=$cards CUBLAS_WORKSPACE_CONFIG=:4096:8 bash tests/run_vta_tracks.sh tests/b1_mlp265.py "$folder" smoke > "$folder/smoke_$(date +%s).log" 2>&1
fi
if [[ ! -f "$folder/train_done.json" ]]; then
  cards=$(pick)
  echo "training GPUs $cards"
  CUDA_VISIBLE_DEVICES=$cards bash tests/run_vta_tracks.sh tests/b1_mlp265.py "$folder" train > "$folder/train_$(date +%s).log" 2>&1
fi
if [[ -f "$folder/multi/B1/pause.request" ]]; then exit 0; fi
if [[ ! -f "$folder/train_done.json" ]]; then exit 1; fi
if [[ ! -f "$folder/alt_done" ]]; then
  cards=$(pick)
  CUDA_VISIBLE_DEVICES=$cards bash tests/run_vta_tracks.sh tests/b1_mlp265.py "$folder" seeds > "$folder/seeds_$(date +%s).log" 2>&1
  touch "$folder/alt_done"
fi
for demo in 14 22 43; do
  if [[ ! -f "$folder/closed_${demo}_done" ]]; then
    cards=$(pick)
    CUDA_VISIBLE_DEVICES=$cards bash tests/run_vta_tracks.sh tests/b1_mlp265.py "$folder" closed --demo "$demo" > "$folder/closed_${demo}_$(date +%s).log" 2>&1
    touch "$folder/closed_${demo}_done"
  fi
done
bash tests/run_vta_tracks.sh tests/report_b1_mlp265.py "$folder"
