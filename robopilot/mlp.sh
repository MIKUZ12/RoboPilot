#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD:$PWD/alpha-src:$PWD/robopilot_v3_5_data:$PWD/robopilot_v3_4_data:$PWD/robopilot_v3_3_data"
config="${ROBOPILOT_CONFIG:-$PWD/robopilot/config.yaml}"
if [[ -n "${ROBOPILOT_CONFIG:-}" ]]; then
  source "$PWD/robopilot_v3_7_data/env.sh"
fi
unset PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=$PWD/runs/$MLP_TASK_ID
mkdir -p "$root"
exec > >(tee -a "$root/node-${MLP_ROLE_INDEX}.log") 2>&1
trap 'touch "$root/failed-$MLP_ROLE_INDEX"' ERR
echo "starting $MLP_TASK_ID rank $MLP_ROLE_INDEX of $MLP_WORKER_NUM, master $MLP_WORKER_0_HOST:$MLP_WORKER_0_PORT"
python -m torch.distributed.run --nnodes=3 --nproc-per-node=8 --node-rank="$MLP_ROLE_INDEX" \
 --master-addr="$MLP_WORKER_0_HOST" --master-port="$MLP_WORKER_0_PORT" \
 -m robopilot.train --config "$config" --output "$root/train" "$@"
