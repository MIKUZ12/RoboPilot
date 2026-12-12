set -eu
cd "$(dirname "$0")"
export PATH="$(realpath ../.venv)/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from common import *
q=load(R/'alignment_report.json')
print(q['total'])
assert q['total']['alignment_status']=={'ok':q['total']['episodes']}
assert q['total']['annotation_status'].get('ok',0)>0
PY
python process.py pilot
