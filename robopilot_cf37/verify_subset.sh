#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
while ! python - <<'PY'
from robopilot_cf37.reader import *
import json,sys
sys.exit(not all(json.loads((D/'annotations'/(r['episode_uid']+'.json')).read_text()).get('revision')==3 for r in episodes()[:35]))
PY
do [[ ! -e robopilot_cf37/reports/mask-failure875 ]] || exit 1;sleep 10;done
python -m robopilot_cf37.detail fill_pen_holder insert_tubes put_bottles_into_dustbin build_tower
python -m robopilot_cf37.index --pilot
