#!/usr/bin/env bash
set -euo pipefail

base=$(realpath "$1")
out=$(realpath "$2")
IFS=, read -r g0 g1 g2 g3 <<< "$CUDA_VISIBLE_DEVICES"
test -n "$g3"
run=(bash tests/run_vta_tracks.sh)
driver=tests/train_wan_robomaster_v05.py
eval_driver=tests/eval_wan_robomaster_v05.py
export NCCL_IB_DISABLE=1
trap 'status=$?; printf "%s exit=%s\n" "$(date -u +%FT%TZ)" "$status" >> "$out/lifecycle.log"' EXIT

test -s "$out/v0_2000_forensics.md"
printf '%s prepare on %s\n' "$(date -u +%FT%TZ)" "$CUDA_VISIBLE_DEVICES" >> "$out/lifecycle.log"
"${run[@]}" "$driver" "$out" prepare > "$out/prepare.log" 2>&1
printf '%s fresh post-training optimizer\n' "$(date -u +%FT%TZ)" >> "$out/lifecycle.log"
"${run[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 \
    "$driver" "$out" train --base "$base" > "$out/train.log" 2>&1
"${run[@]}" "$driver" "$out" summary >> "$out/train.log" 2>&1
printf '%s sealed Val evaluation\n' "$(date -u +%FT%TZ)" >> "$out/lifecycle.log"
CUDA_VISIBLE_DEVICES="$g0,$g1" "${run[@]}" "$eval_driver" "$base" "$out" run --shard 0 > "$out/val_gpu0.log" 2>&1 &
first=$!
CUDA_VISIBLE_DEVICES="$g2,$g3" "${run[@]}" "$eval_driver" "$base" "$out" run --shard 1 > "$out/val_gpu1.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
if (( status != 0 )); then exit "$status"; fi
"${run[@]}" "$eval_driver" "$base" "$out" summary > "$out/val_summary.log" 2>&1
"${run[@]}" tests/archive_wan_robomaster_v0.py "$out" final > "$out/tos_final.log" 2>&1
printf '%s complete\n' "$(date -u +%FT%TZ)" >> "$out/lifecycle.log"
