#!/bin/bash
set -euo pipefail
export P=/ML-vePFS/novel_rd/jesse
export R=$P/experiments/robopilot-v3.3-data-engine B=$P/experiments/robodojo-h20-warp D=$P/code/RoboDojo
export RP_STEP=${RP_STEP:-35000}
export OUT=$R/runs/dojo35-step$RP_STEP W=$R/runs/t-20261212222821-gzbzc/train
if [[ ${RP_NATIVE:-0} == 1 ]]; then
  export OUT=$OUT-a800${RP_VARIANT:-}
elif [[ ${RP_TRACE:-} == 1 ]]; then export OUT=$OUT-terra/diagnostics; fi
if [[ ${RP_TERRA:-} == 1 ]]; then
  export OUT=$OUT-terra
  export CODEX_BIN=$OUT/terra_bridge.py GPT_CODEX_AUTH_HOME=$P/experiments/steer-s1-robodojo-terra-csKRn3tc/relay_marker GPT_REASONING_EFFORT=medium
  export RETRY_EGG=1
fi
cd "$R"
export PATH="$R/.venv/bin:$PATH" PYTHONPATH="$R:$R/alpha-src:$R/robopilot_v3_5_data:$R/robopilot_v3_4_data:$R/robopilot_v3_3_data"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME
export TAG="rp35_${MLP_TASK_ID//-/_}" SOCKET="/tmp/rp35_${MLP_ROLE_INDEX}_$$"
work=$OUT/$TAG
mkdir -p "$work"
log="$work/worker-$MLP_ROLE_INDEX.log"
exec > >(tee "$log") 2>&1
trap 'rc=$?; echo $rc > "$work/exit-$MLP_ROLE_INDEX"; if [[ -n "${pid:-}" ]]; then kill "$pid" || true; fi; rm -f "$SOCKET"' EXIT
nvidia-smi --query-gpu=index,name,driver_version,uuid --format=csv
python -u -m robopilot.dojo_eval server &
pid=$!
until [[ -S "$SOCKET" ]]; do kill -0 "$pid" || exit 1; sleep 2; done
while read -r task; do
  if ! mkdir "$work/$task" 2>/dev/null; then continue; fi
  echo "Starting $task"
  rc=0
  if [[ $task == cover_blocks || $task == imitate_sorting_sequence ]];then export RP_TRACE=1;else unset RP_TRACE;fi
  timeout -k 10 4200 bash robopilot/dojo_sim.sh "$task" > "$work/$task/sim.log" 2>&1 || rc=$?
  echo "$rc" > "$work/$task/exit"
  echo "$task exit $rc"
  if ((rc)); then tail -16 "$work/$task/sim.log"; exit "$rc"; fi
done < "$OUT/$1"
