#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
world=$2
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
group(){
    local mode=$1 pids=() failed=0
    for ((rank=0;rank<world;rank++)); do
        CUDA_VISIBLE_DEVICES="$rank" MUJOCO_EGL_DEVICE_ID="$rank" bash tests/run_vta_tracks.sh \
            tests/v2_canonical_resync.py "$out" "$mode" "$rank" "$world" \
            > "$out/${mode}_${rank}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}
if [[ ! -s "$out/pilot_complete.json" ]]; then
    group pilot
    bash tests/run_vta_tracks.sh tests/v2_canonical_resync_gate.py "$out"
fi
group full
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 bash tests/run_vta_tracks.sh tests/v2_canonical_resync_compat.py "$out"
bash tests/run_vta_tracks.sh tests/v2_canonical_resync_index.py "$out"
