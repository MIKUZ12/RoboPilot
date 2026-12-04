#!/usr/bin/env bash
set -euo pipefail
root_dir=/ML-vePFS/novel_rd/jesse
prefix="$root_dir/envs/openwam-libero"
exp_dir="$root_dir/experiments/idm-wrist-r1"
export PYTHONPATH="$root_dir/code/OpenWAM/src:$root_dir/code/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export OPEN_WAM_LOCAL_PATHS="$exp_dir/local_paths.yaml"
export LIBERO_CONFIG_PATH="$exp_dir/libero-config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$root_dir/.cache/book-egl/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${BOOK_GPU:-5}"
export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES"
export NUMBA_CACHE_DIR="$root_dir/.cache/numba"
export HF_HOME="$root_dir/.cache/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
entry=$1
shift
exec "$prefix/bin/python" -u "$root_dir/code/tests/$entry" "$@"
