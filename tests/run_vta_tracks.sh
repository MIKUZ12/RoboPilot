#!/usr/bin/env bash
set -euo pipefail
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
export PYTHONPATH="$base/code/OpenWAM/src:$base/code/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$base/experiments/idm-wrist-r1/libero-config" OPEN_WAM_LOCAL_PATHS="$base/experiments/idm-wrist-r1/local_paths.yaml"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LD_LIBRARY_PATH="$base/.cache/book-egl/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="$base/.cache/huggingface" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_CACHE_DIR="$base/.cache/numba"
exec "$base/envs/openwam-libero/bin/python" -u "$@"
