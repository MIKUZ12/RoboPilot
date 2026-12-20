#!/bin/bash
set -euo pipefail
X="$RP_SUPPORT"
mkdir -p "$X/logs"
T="$RT_INSTALL"
export PATH="$T/sim-env/bin:$PATH" CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=5 OMP_NUM_THREADS=1
build="$X/runtime/a800"
mkdir -p "$build"
cd "$T/RoboTwin/envs/curobo"
tar --exclude='*.so' --exclude='__pycache__' -cf - src/curobo setup.py | tar -xf - -C "$build"
cd "$build"
tmp=$(mktemp -d /dev/shm/rt37-cu.XXXXXXXX)
trap 'echo $? > "$X/logs/build.exit"' EXIT
python setup.py build_ext --build-lib "$build/src" --build-temp "$tmp"
n=0
for so in "$build"/src/curobo/curobolib/*.so;do
 cuobjdump -lelf "$so" |grep 'sm_80'
 n=$((n+1))
done
test "$n" = 5
rm -rf -- "$tmp"
