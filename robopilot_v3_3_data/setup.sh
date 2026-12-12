set -eu
cd "$(dirname "$0")"
export O=${O:-/ML-vePFS/novel_rd/jesse/code/OpenWAM-alpha}
export V=$(realpath ../.venv)
test -x "$V/bin/python" || uv venv --python 3.11 "$V"
# build from an isolated checkout so setuptools will never write into upstream
test -d ../alpha-src || git clone --local --no-hardlinks "$O" ../alpha-src
git -C ../alpha-src checkout --detach 74457862cd39f4f0147e99eced627931a5617ed1
uv pip install --python "$V/bin/python" ../alpha-src 'torch==2.8.0' 'torchvision==0.23.0' 'numpy<2.3' 'opencv-python==4.11.0.86' 'transformers==5.10.4' 'pyarrow==24.0.0' 'h5py==3.16.0' 'setuptools<81' 'imageio-ffmpeg' 
