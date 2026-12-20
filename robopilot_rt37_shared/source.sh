#!/bin/bash
cd "$(dirname "$0")/.."
source robopilot_v3_7_data/env.sh
python -u -m robopilot_rt37_shared.source >robopilot_rt37_shared/logs/source.log 2>&1
echo $? >robopilot_rt37_shared/logs/source.exit
