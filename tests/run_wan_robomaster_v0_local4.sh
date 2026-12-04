#!/usr/bin/env bash
set -euo pipefail

out=$(realpath "$1")
IFS=, read -r g0 g1 g2 g3 <<< "$CUDA_VISIBLE_DEVICES"
test -f "$out/local_4h20_handoff.json"
run=(bash tests/run_vta_tracks.sh)
export NCCL_IB_DISABLE=1
trap 'printf "%s\n" "$(date -u +%FT%TZ) local4_exit=$?" >> "$out/local4_lifecycle.log"' EXIT
printf '%s\n' "$(date -u +%FT%TZ) local four-card training start on $CUDA_VISIBLE_DEVICES" >> "$out/local4_lifecycle.log"

driver=tests/train_wan_robomaster_v0_fm.py
"${run[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 \
    "$driver" "$out" train >> "$out/local4_train.log" 2>&1
"${run[@]}" "$driver" "$out" summary >> "$out/local4_train.log" 2>&1

test -f "$out/Val-v0-frozen/manifest.json"
CUDA_VISIBLE_DEVICES="$g0,$g1" "${run[@]}" tests/eval_wan_robomaster_v0_closed.py "$out" run --shard 0 --world 2 \
    >> "$out/val_gpu0.log" 2>&1 &
first=$!
CUDA_VISIBLE_DEVICES="$g2,$g3" "${run[@]}" tests/eval_wan_robomaster_v0_closed.py "$out" run --shard 1 --world 2 \
    >> "$out/val_gpu1.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
if (( status != 0 )); then exit "$status"; fi
"${run[@]}" tests/eval_wan_robomaster_v0_closed.py "$out" summary >> "$out/val_summary.log" 2>&1
"${run[@]}" tests/archive_wan_robomaster_v0.py "$out" final > "$out/tos_final.log" 2>&1
