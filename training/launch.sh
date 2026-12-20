#!/usr/bin/env bash
# One invocation per training node. Use a fresh output directory on a shared filesystem.
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
source robopilot_v3_7_data/env.sh
case "$1" in
  robotwin) module=rt37_cos10; nodes=2; export OPENWAM_VAE_FULLCLIP=1;;
  robodojo)
    module=cf37_recovery
    nodes=3
    export LOCAL_RESTORE="${LOCAL_RESTORE:-$(mktemp -d)}"
    mkdir -p "$LOCAL_RESTORE"
    ;;
  *) echo "usage: bash training/launch.sh robotwin|robodojo OUTPUT [trainer arguments]" >&2; exit 2;;
esac
domain=$1
out=$2
shift 2
export PYTHONPATH="$repo/training/$domain:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENWAM_FUSED_ROPE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cfg="$repo/training/$domain/$module/train.yaml"
if [ "$domain" = robotwin ] && [ -n "$JITTER_RGB" ]; then
    python -B -m "$module.stage" worker
fi
set -u
exec python -B -u -m torch.distributed.run --nnodes="$nodes" --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m "$module.train" --config "$cfg" --output "$out" "$@"
