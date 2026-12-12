set -eu
site=lib/python3.11/site-packages
src=/ML-vePFS/novel_rd/jesse/envs/openwam-libero/$site
dst=$(realpath ../.venv)/$site
# Isolated copies of compatible CUDA binaries already present on this server.
for t in torch torch-2.8.0.dist-info functorch torchgen torchvision torchvision.libs torchvision-*.dist-info triton triton-*.dist-info nvidia nvidia_*.dist-info; do
 for f in "$src"/$t; do
  if test -e "$f" && ! test -e "$dst/$(basename "$f")"; then cp -a --reflink=auto "$f" "$dst/"; fi
 done
done
bash setup.sh
python env.py
