set -eu
cd "$(dirname "$0")"
export PATH="$(realpath ../.venv)/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python env.py
uv pip freeze --python ../.venv/bin/python > environment.txt
python native.py
