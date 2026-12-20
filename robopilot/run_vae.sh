#!/bin/bash
# One eight-GPU host. Set VAE_NODES for the combined local/MLP allocation.
set -euo pipefail
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
export PYTHONUNBUFFERED=1 MKL_NUM_THREADS=1
node=${VAE_NODE:-${MLP_ROLE_INDEX:?}}
world=$((8 * ${VAE_NODES:?}))
root="runs/sep-vae/${VAE_RUN:?}"
mkdir -p "$root"
trap 'touch "$root/failed-$node"' ERR
pids=()
for gpu in {0..7}; do
  rank=$((8*node+gpu))
  CUDA_VISIBLE_DEVICES=$gpu python -m robopilot.preencode --rank "$rank" --world "$world" >"$root/worker-$rank.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
touch "$root/done-$node"
