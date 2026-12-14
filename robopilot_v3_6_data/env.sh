export O="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export R="$(dirname "$O")"
export PATH="$R/.venv/bin:$PATH"
export PYTHONPATH="$O:$R:$R/alpha-src:$R/robopilot_v3_5_data:$R/robopilot_v3_4_data:$R/robopilot_v3_3_data"
export FFMPEG="${FFMPEG:-$(dirname "$R")/steer-s1-robodojo-terra-csKRn3tc/bin/ffmpeg}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
