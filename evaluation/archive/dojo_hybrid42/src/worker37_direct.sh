#!/bin/bash
set -euo pipefail
umask 077
export P="$RP_WORKSPACE"
export E="$RP_PROJECT" DP="$ROBODOJO_PATH"
export DE="$RP_RUN"
export OUT=$DE/trials
export W="$RP_TRAIN"
export CODEX_BIN GPT_CODEX_AUTH_HOME GPT_REASONING_EFFORT=medium
export ROBODOJO_SKILL_ROOT="$DE/robodojo-visual-wam"
export RP_TERRA=1 RP_NATIVE=1 RP_OBJECT=1 RP_STEP=193340
export SOCKET="/tmp/rp37dj_$$" TOKENIZERS_PARALLELISM=false
cd "$E"
source robopilot_v3_7_data/env.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset PYTHONHOME
export OMP_NUM_THREADS=2
base=rp37s_${MLP_TASK_ID//-/_}
job="$DE/jobs/$base"
mkdir -p "$job"
exec > >(tee "$job/worker.log") 2>&1
trap 'rc=$?; echo "$rc" > "$job/exit"; if [[ -n "${pid:-}" ]];then kill "$pid" || true;fi; rm -f "$SOCKET"' EXIT
nvidia-smi --query-gpu=index,name,driver_version --format=csv|tee "$job/accelerator"
grep -q A800 "$job/accelerator"
test -s "$W/robopilot.safetensors"

python -Bu "$DE/src/recorder37.py" &
pid=$!
until [[ -S "$SOCKET" ]]; do kill -0 "$pid" || exit 1; sleep 3; done
for slot in "$@";do
    task=${slot#*_l0?_}
    export RP_LAYOUT=$(python -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["cases"][sys.argv[2]]["layout"])' "$DE/design.json" "$slot")
    attempts=(1 2 3)
    for attempt in "${attempts[@]}";do
        export TAG="${base}_${slot}_a$attempt"
        path="$OUT/$TAG/$task"
        if [[ -s "$DE/decisions/$slot/$attempt.json" ]];then
           if grep -q '"stop": true' "$DE/decisions/$slot/$attempt.json";then break;fi
           continue
        fi
        mkdir -p "$OUT/$TAG"
        mkdir "$path"
        python -Bu "$DE/src/memory37.py" "$path" "$task" "$attempt" "$slot"
        echo "simulation starts $task $attempt"
        rc=0
        D="$DP" timeout -k 20 6800 bash "$DE/src/sim37.sh" "$task" > "$path/sim.log" 2>&1 || rc=$?
        echo "$rc" > "$path/exit"
        if ((rc)); then tail -8 "$path/sim.log"; exit "$rc"; fi
        python -Bu "$DE/src/check37.py" "$path"
        # The host verifies native evidence and the early stop rule before releasing this barrier.
        for i in {1..450};do
            if [[ -e "$DE/decisions/$slot/$attempt.json" ]];then break;fi
            if [[ -e "$job/review_error" ]];then echo "review failed"; exit 5;fi
            sleep 2
        done
        test -s "$DE/decisions/$slot/$attempt.json"
        if grep -q '"stop": true' "$DE/decisions/$slot/$attempt.json";then break;fi
    done
done
