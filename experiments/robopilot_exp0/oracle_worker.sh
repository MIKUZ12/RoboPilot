#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
worktree=$(cd "$here/../.." && pwd -P)
run=$(dirname "$worktree")
project=$(cd "$run/../.." && pwd -P)
suite="$project/experiments/steer-s1-robodojo-terra-csKRn3tc"
worker="$run/oracle_worker/${EXP0_ATTEMPT:-a800}"
mkdir -p "$worker"
exec > >(tee -a "$worker/launch.log") 2>&1
trap 'printf "%s\n" "$?" > "$worker/job.exit"' EXIT
date -u +%FT%TZ > "$worker/job.started"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader | tee "$worker/gpus.csv"
cp "$suite/simulator_env.sh" "$worker/simulator_env.sh"
ln -sfn "$suite/gl-libraries" "$worker/gl-libraries"
export ROBODOJO_DRIVER_MODE=container STEER_DOJO_RUNTIME_ROOT="$worker" STEER_DOJO_CUDA_FIRST=1
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
export PATH="$suite/bin:$PATH"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export ROBODOJO_PATH="$project/code/RoboDojo"
export POLICY_PYTHON="$project/envs/steer-s1-libero/bin/python"
export EVAL_PYTHON="$here/oracle_client.sh"
export ROBODOJO_RUNTIME_DEPS="$suite/client-deps"
export PYTHONPATH="$worktree:$suite:$suite/client-deps:${PYTHONPATH:-}"
export CKPT_DIR="$project/ckpt/steers1/Steer-S1-RoboDojo"
export CKPT_NAME=checkpoint_step_54390.safetensors
export EPISODES=1 GPU_IDS=0 SEED=0 ROBODOJO_RENDER_INTERMEDIATE=1 ROBODOJO_TEXT_ONLY_TASKS=
export EXP0_DRAWER_REPLAY="$run/inputs/replay/drawer"
cd "$worktree"
if [[ $# == 0 ]]; then set -- drawer_near garage_pick mouse_pick garage_hold garage_release drawer_far; fi
export EPISODES=$#
EXP0_ORACLE_CASES=$(IFS=,; printf '%s' "$*")
export EXP0_ORACLE_CASES
export EXP0_ORACLE_OUTPUT="$run/results/oracle"
mkdir -p "$EXP0_ORACLE_OUTPUT"
port=19851
if [[ "${1:-}" == replay_* ]]; then port=19861; fi
dest="$EXP0_ORACLE_OUTPUT/${EXP0_ATTEMPT:-a800}"
bash benchmarks/robodojo/run_eval.sh --only organize_table --port-base "$port" \
    --output-dir "$dest" --denoise-steps 10 --task-timeout-s 3600
for mode in "$@"; do test -s "$EXP0_ORACLE_OUTPUT/$mode/measurement.json"; done
