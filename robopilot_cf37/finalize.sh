#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
r=robopilot_cf37/reports
trap 'echo $? > "$r/finalize.exit"' EXIT
check() {
  if compgen -G "$r/fail-*" >/dev/null || [[ -f $r/mask-failure875 ]];then echo 'worker failed';exit 1;fi
}
while [[ ! -f $r/mask-done875 ]];do check;sleep 12;done
python -u -m robopilot_cf37.index
python -u -m robopilot_cf37.draw
while [[ ! -f $r/done-0 || ! -f $r/done-6 || ! -f $r/done-8 ]];do check;sleep 12;done
python -u -m robopilot_cf37.smoke --all
