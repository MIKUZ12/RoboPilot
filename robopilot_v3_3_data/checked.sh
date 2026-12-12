set -eu
cd "$(dirname "$0")"
export PATH="$(realpath ../.venv)/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash pilot.sh
python windows.py pilot
python visuals.py
python gates.py
bash full.sh
python report.py
