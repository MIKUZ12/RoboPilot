#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
export MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
d=robopilot_rt37_shared
m=$d/logs
wait_done(){
 while [[ ! -s $1.exit ]];do
  if grep -Eq '^Traceback|^OSError:|^RuntimeError:|^torch.OutOfMemoryError:' "$m"/{sam,vae}-*.log; then echo "worker failure";exit 1;fi
  sleep 45
 done
 test "$(cat "$1.exit")" = 0
}
stage(){
 echo "$1" >"$m/stage"
 python -m "$d.$1" >"$m/$1.log" 2>&1
}
trap 'echo $? >"$m/finish.exit"' EXIT
wait_done "$m/source"
if [[ $(find "$d/states" -name "*.npy" 2>/dev/null |wc -l) != "2500" ]]; then stage compact; fi
wait_done "$m/annotations"
stage index
wait_done "$m/encode"
wait_done "$d/reports/probe"
stage verify
stage mask_audit
stage inspect_masks
stage videos
stage report
echo done >"$m/stage"
