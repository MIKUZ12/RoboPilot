set -eu
cd "$(dirname "$0")"
export PATH="$(realpath ../.venv)/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python process.py full --workers "${WORKERS:-16}" || python process.py full --workers 8
python windows.py full
