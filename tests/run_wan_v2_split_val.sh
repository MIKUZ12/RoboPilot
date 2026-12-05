#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
role=$2
cd "$(dirname "$0")/.."
case "$role" in
    long) gpus=(0 1 2 3 4 5 6 7) ;;
    local) read -r -a gpus < "$out/split_local_gpu" ;;
    *) exit 2 ;;
esac
exec 9>"$out/$role.lock"
flock -n 9
world=${#gpus[@]}
schedule=$(python - "$out/candidate_config.json" "$role" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    plan = json.load(stream)['evaluation']
for step in sorted(plan, key=int, reverse=True):
    for mode in plan[step]:
        if (mode == 'long') == (sys.argv[2] == 'long'):
            print(step, mode)
PY
)
while read -r step mode; do
    pids=()
    for rank in "${!gpus[@]}"; do
        if [[ $mode == tier1 ]]; then
            args=(tests/wan_v2_tier1.py "$out" --step "$step" --rank "$rank" --world "$world")
        else
            args=(tests/wan_v2_assess.py "$out" "$step" "$mode" "$rank" "$world")
        fi
        CUDA_VISIBLE_DEVICES=${gpus[rank]} MUJOCO_EGL_DEVICE_ID=${gpus[rank]} bash tests/run_vta_tracks.sh "${args[@]}" > "$out/eval_${mode}_${step}_${rank}.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0)) || exit 1
done <<< "$schedule"
exec 8>"$out/summary.lock"
flock 8
touch "$out/$role.complete"
if [[ -f "$out/local.complete" && -f "$out/long.complete" ]]; then
    bash tests/run_vta_tracks.sh tests/report_wan_v2_results.py "$out"
fi
