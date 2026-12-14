export V37="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$V37/../robopilot_v3_6_data/env.sh"
export PYTHONPATH="$V37:$PYTHONPATH"
export OMP_NUM_THREADS=1
