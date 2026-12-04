#!/usr/bin/env bash
set -euo pipefail
base="$1"
post="$2"
out="$3"
entry=tests/eval_v05_oracle_scheduler.py
run=(bash tests/run_vta_tracks.sh)
trap 'code=$?; printf "%s exit=%s\n" "$(date -u +%FT%TZ)" "$code" >> "$out/lifecycle.log"' EXIT

test -s "$out/contract_audit.json"
test -s "$out/sealed_protocol.json"
printf '%s starts fixed replay and Oracle Val\n' "$(date -u +%FT%TZ)" >> "$out/lifecycle.log"
pids=()
for shard in 0 1 2; do
    CUDA_VISIBLE_DEVICES=7 "${run[@]}" "$entry" "$base" "$post" "$out" replay --shard "$shard" --world 3 \
        > "$out/replay_$shard.log" 2>&1 &
    pids+=("$!")
done
cards=(0 3 1)
for shard in 0 1 2; do
    CUDA_VISIBLE_DEVICES="${cards[shard]}" "${run[@]}" "$entry" "$base" "$post" "$out" adaptive --shard "$shard" --world 3 \
        > "$out/adaptive_$shard.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
(( status == 0 )) || exit "$status"
"${run[@]}" "$entry" "$base" "$post" "$out" summary > "$out/summary.log" 2>&1
