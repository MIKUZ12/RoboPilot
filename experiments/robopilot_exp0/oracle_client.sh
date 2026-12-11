#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
project=$(cd "$here/../../../../.." && pwd -P)
suite="$project/experiments/steer-s1-robodojo-terra-csKRn3tc"
source "$STEER_DOJO_RUNTIME_ROOT/simulator_env.sh"
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" == --kit_args ]]; then
        args[i+1]+=" $ROBODOJO_KIT_ARGS --ext-folder $suite/kit-exts --/app/extensions/registryEnabled=false --/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false"
        break
    fi
done
exec "$project/envs/robodojo-isaac51-check/bin/python" -u "$here/oracle_entry.py" "${args[@]:3}"
