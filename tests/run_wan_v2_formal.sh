#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
cd "$(dirname "$0")/.."
if [[ ${2:-} == --eval-only && -f "$out/split_local_gpu" ]]; then
    exec bash tests/run_wan_v2_split_val.sh "$out" long
fi
exec 9>"$out/formal.lock"
flock -n 9
if [[ ${2:-} == --eval-only ]]; then
    test -d "$out/training/step_10000/action"
    test -s "$out/training/step_10000/video.pt"
else
    test ! -e "$out/training"
    bash tests/run_vta_tracks.sh tests/check_wan_v2_release.py "$out" > "$out/preflight_at_launch.json"
    export NCCL_IB_DISABLE=1
    nvidia-smi --query-gpu=index,name,memory.total --format=csv > "$out/formal_allocation.csv"
    bash tests/run_vta_tracks.sh -m torch.distributed.run --standalone --nproc-per-node=8 tests/train_wan_v2_spatial.py "$out" > "$out/formal.log" 2>&1
fi
run_assessment() {
    local step=$1 mode=$2
    local -a workers=()
    local status=0
    for rank in {0..7}; do
        if [[ $mode == tier1 ]]; then
            CUDA_VISIBLE_DEVICES=$rank bash tests/run_vta_tracks.sh tests/wan_v2_tier1.py "$out" --step "$step" --rank "$rank" --world 8 > "$out/eval_${mode}_${step}_${rank}.log" 2>&1 &
        else
            CUDA_VISIBLE_DEVICES=$rank bash tests/run_vta_tracks.sh tests/wan_v2_assess.py "$out" "$step" "$mode" "$rank" 8 > "$out/eval_${mode}_${step}_${rank}.log" 2>&1 &
        fi
        workers+=("$!")
    done
    for job in "${workers[@]}"; do wait "$job" || status=1; done
    return "$status"
}
schedule=$(bash tests/run_vta_tracks.sh -c 'import json, sys
with open(sys.argv[1]) as config:
    for step, modes in json.load(config)["evaluation"].items():
        for mode in modes:
            print(step, mode)' "$out/candidate_config.json")
while read -r step mode; do
    run_assessment "$step" "$mode"
done <<< "$schedule"
bash tests/run_vta_tracks.sh tests/report_wan_v2_results.py "$out"
