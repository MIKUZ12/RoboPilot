#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
cd "$(dirname "$0")/.."
for step in 10000 8000; do
    pids=()
    for gpu in {0..7}; do
        CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu \
            bash tests/run_vta_tracks.sh tests/repair_wan_v2_videos.py \
            "$out" "$step" long "$gpu" "$((gpu+8))" "$((gpu+16))" \
            > "$out/video_replays/long_${step}_${gpu}.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0)) || exit 1
done
