#!/usr/bin/env bash
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
export RP_PROJECT="$(cd ../.. && pwd)"
export PYTHONPATH="$base:$RP_PROJECT" PYTHONDONTWRITEBYTECODE=1
export ZD="$ZR/host" RT_INSTALL ZR
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$RP_PROJECT/.venv/bin/python"
if ! test -x "$py";then py=python3;fi
case "$1" in
  prepare)
    exec "$py" -B prepare.py;;
  check)
    "$py" -B prepare.py --verify-only
    exec "$py" -B test_routing.py;;
  host)
    : "$STEER_S1_ROOT"
    export ZH="$(mktemp -d /dev/shm/rp37-XXXXXXXX)" LOCAL_MODELS=1 RP_HUBS=4
    mkdir -p "$ZH/private" "$ZH/tmp"
    export TMPDIR="$ZH/tmp"
    trap 'rc=$?; echo "$rc" > "$ZD/coordinator.rc"; rm -rf -- "$ZH"' EXIT
    "$py" -B freeze_metadata.py
    "$py" -Bu manager.py 2>&1 | tee -a "$ZD/coordinator.log";;
  reopen)
    exec "$py" -Bu repair_admission.py;;
  reserve)
    : "$RTO"
    shift
    exec "$py" -Bu recover_seed.py "$@";;
  verify-start)
    [[ "$2" =~ ^[1-9][0-9]{0,2}$ ]]
    exec "$py" -Bu retry_expert_only.py "$2";;
  recheck)
    : "$STEER_S1_ROOT"
    [[ "$2" =~ ^[1-9][0-9]{0,2}$ ]]
    job="$(printf 'rthybrid-%03d' "$2")"
    test -f "$ZR/stations/$job-0/assigned.json"
    test ! -e "$ZR/queue/$job"
    exec bash "$ZR/worker_recheck_$2/worker.sh" "$job" 1;;
  gpu)
    [[ "$2" =~ ^rthybrid-[0-9]{3}$ ]]
    [[ "$3" =~ ^[1-6]$ ]]
    : "$STEER_S1_ROOT"
    test ! -e "$ZR/queue/$2/worker.log"
    exec bash "$base/worker.sh" "$2" "$3";;
  *)
    echo 'usage: bash run.sh prepare|check|host|gpu rthybrid-001 3|reopen|reserve CASE NUMBER [fresh|SEEDS...]|verify-start NUMBER|recheck NUMBER' >&2
    exit 2;;
esac
