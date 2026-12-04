#!/usr/bin/env bash
# Finish a detached Oracle evaluation after its launcher is interrupted.
set -euo pipefail
base="$1"
post="$2"
out="$3"
shift 3
test "$#" -eq 3
for pid in "$@"; do
    [[ "$(tr '\0' ' ' < "/proc/$pid/cmdline")" == *"tests/eval_v05_oracle_scheduler.py $base $post $out adaptive"* ]]
done
printf '%s recovered monitor attached to %s\n' "$(date -u +%FT%TZ)" "$*" >> "$out/lifecycle.log"
trap 'rc=$?; printf "%s recovered monitor exit=%s\n" "$(date -u +%FT%TZ)" "$rc" >> "$out/lifecycle.log"' EXIT
for pid in "$@"; do
    while [[ -r "/proc/$pid/stat" && "$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)" =~ [RSDTtXxKWPIN] ]]; do
        sleep 30
    done
done
test "$(find "$out/val_step2000" -name scheduler_physics.json | wc -l)" -eq 24
test "$(find "$out/fixed_reconstructed" -name scheduler_physics.json | wc -l)" -eq 24
bash tests/run_vta_tracks.sh tests/eval_v05_oracle_scheduler.py "$base" "$post" "$out" summary > "$out/summary.log" 2>&1
