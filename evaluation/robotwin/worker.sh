#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0
B=$(cd "$(dirname "$0")" && pwd)
E="$RP_PROJECT"
T="$RT_INSTALL"
P="$(dirname "$E")"
S="$STEER_S1_ROOT"
D="$ZR/queue/$1"
export X="$ZR" ZR E P T S D
export LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONIOENCODING=UTF-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RT37_GUIDE=terra
unset PYTHONHOME
cd "$E"
mkdir -p "$D"
exec > >(tee -a "$D/worker.log") 2>&1
trap 'echo $? > "$D/exit"' EXIT
date --utc
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv|tee "$D/gpu.csv"
grep -q 'A800' "$D/gpu.csv"
base=$(mktemp -d /tmp/rptwin.XXXXXXXX)
df -h /dev/shm /tmp
ffmpeg=$(find "$E/.venv/lib/python3.11/site-packages/imageio_ffmpeg/binaries" -name 'ffmpeg-linux-*'|head -1)
ln -s "$ffmpeg" "$base/ffmpeg"
export PATH="$base:$PATH"
export ZCACHE="$base/train"
mkdir -p "$ZCACHE"
cp "$ZR/cache/train/"{complete,run.json} "$ZCACHE/"
w=robopilot.safetensors
if [[ "$(df --output=avail -B1 /dev/shm|tail -1)" -gt 27000000000 ]];then
  localfile=$(mktemp -p /dev/shm rptwin.XXXXXX)
  cp "$ZR/cache/train/$w" "$localfile"
  ln -s "$localfile" "$ZCACHE/$w"
else
  ln -s "$ZR/cache/train/$w" "$ZCACHE/$w"
fi
echo "19d25288a1b5415f5f626d291677be519b7c9cddefc870dffa5840f58f57eef4" >"$ZCACHE/validated"
echo "$(cat "$ZCACHE/validated")  $ZCACHE/$w" | sha256sum -c -
export JOBNAME="$1" N_LANES="$2" TMPBASE="$base"
export XDG_CACHE_HOME="$base/pcache" TORCH_EXTENSIONS_DIR="$base/pextensions" TMPDIR="$base"
(source "$E/robopilot_v3_7_data/env.sh"; export PYTHONPATH="$B:$PYTHONPATH:$S"; cd "$B";exec python -u -m rt37_jitter_eval.policy eval) >"$D/wam.log" 2>&1 &
    service=$!

lane() (
    set -euo pipefail
    export LANE="$1" ROLE="$2"
    log="$D/$LANE"
    mkdir -p "$log" "$ZR/stations/$LANE"
    exec >"$log/worker.log" 2>&1
    tmp="$base/$LANE"
    mkdir -p "$tmp/graphics"
    export SOCKET="$base/s$2.sock" ROBOTWIN_RUNTIME_ROOT="$tmp/runtime" ROBOTWIN_PATH="$T/RoboTwin"
    export XDG_CACHE_HOME="$tmp/cache" TORCH_EXTENSIONS_DIR="$tmp/extensions" TMPDIR="$tmp"
    onexit() {
        s=$?
        trap - EXIT
        set +e
        true
        echo "$s" >"$log/exit"
        echo "$s" >"$ZR/stations/$LANE/exit"
        exit "$s"
    }
    trap onexit EXIT
    cp "$B/simulator_env.sh" "$tmp/graphics/"
    ln -s "$T/graphics/gl-libraries" "$tmp/graphics/gl-libraries"
    ln -s "$T/graphics/libvulkan.so.1" "$tmp/graphics/libvulkan.so.1"
    export ROBODOJO_DRIVER_MODE=container
    source "$tmp/graphics/simulator_env.sh"
    export LD_LIBRARY_PATH="$tmp/graphics:${LD_LIBRARY_PATH:-}"
    cd "$B"
    export PYTHONPATH="$B:$ZR/runtime/a800/src:$E:$S:$S/benchmarks/robotwin"
    while ! test -S "$SOCKET"; do kill -0 "$service" || { tail -26 "$D/wam.log";exit 1; };sleep 2;done
    while true;do
        n=0
        "$T/sim-env/bin/python" -u -m rt37_jitter_eval.lane </dev/null || n=$?
        if [[ "$n" == 72 ]];then sleep 3; continue;fi
        exit "$n"
    done
)
pids=()
for ((i=0;i<$2;i++));do
  lane "$1-$i" "$i" &
  pids+=("$!")
  sleep 6
done
err=0
for id in "${pids[@]}";do wait "$id" || err=1;done
if (( err ));then kill "$service" 2>/dev/null || :; wait "$service" || :;else wait "$service";fi
exit "$err"
