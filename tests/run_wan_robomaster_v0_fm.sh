#!/usr/bin/env bash
set -euo pipefail

out=$(realpath "$1")
test -f "$out/train_index.json"
test -f "$out/engineering_preflight.json"
run=(bash tests/run_vta_tracks.sh)
driver=tests/train_wan_robomaster_v0_fm.py
trap 'printf "%s\n" "$(date -u +%FT%TZ) exit=$?" >> "$out/lifecycle.log"' EXIT
printf '%s\n' "$(date -u +%FT%TZ) FM-only training launched, pid=$$" >> "$out/lifecycle.log"

CUDA_VISIBLE_DEVICES=0,1 NCCL_IB_DISABLE=1 "${run[@]}" -m torch.distributed.run \
    --standalone --nproc-per-node=2 "$driver" "$out" train >> "$out/train.log" 2>&1
"${run[@]}" "$driver" "$out" summary >> "$out/train.log" 2>&1

while [[ ! -f "$out/Val-v0-frozen/manifest.json" ]]; do
    if [[ -f "$out/val_lock.failed" ]]; then
        printf '%s\n' 'Training completed; validation manifest unresolved.' >> "$out/lifecycle.log"
        exit 14
    fi
    sleep 45
done

CUDA_VISIBLE_DEVICES=0,1 "${run[@]}" tests/eval_wan_robomaster_v0_closed.py "$out" run --shard 0 --world 2 \
    >> "$out/val_gpu0.log" 2>&1 &
first=$!
CUDA_VISIBLE_DEVICES=2,3 "${run[@]}" tests/eval_wan_robomaster_v0_closed.py "$out" run --shard 1 --world 2 \
    >> "$out/val_gpu1.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
if (( status != 0 )); then exit "$status"; fi
"${run[@]}" tests/eval_wan_robomaster_v0_closed.py "$out" summary >> "$out/val_summary.log" 2>&1
