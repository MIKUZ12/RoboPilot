#!/usr/bin/env bash
set -euo pipefail

out=$(realpath "$1")
run=(bash tests/run_vta_tracks.sh)
export NCCL_IB_DISABLE=1
trap 'printf "%s\n" "$(date -u +%FT%TZ) mlp_exit=$?" >> "$out/mlp_lifecycle.log"' EXIT

"${run[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 \
    tests/benchmark_wan_robomaster_v0_mlp.py "$out" >> "$out/mlp_probe.log" 2>&1

for ((i=0; i<80; i++)); do
    [[ ! -f "$out/mlp_handoff.json" ]] || break
    sleep 45
done
test -f "$out/mlp_handoff.json"

driver=tests/train_wan_robomaster_v0_fm.py
"${run[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 \
    "$driver" "$out" train >> "$out/mlp_train.log" 2>&1
"${run[@]}" "$driver" "$out" summary >> "$out/mlp_train.log" 2>&1

test -f "$out/Val-v0-frozen/manifest.json"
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
