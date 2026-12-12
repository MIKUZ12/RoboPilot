set -eu
cd "$(dirname "$0")"
mkdir -p ../sam2
for f in config.json preprocessor_config.json model.safetensors; do
 test -s ../sam2/$f || (curl --retry 2 -fLsS https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/$f -o ../sam2/$f.part && mv ../sam2/$f.part ../sam2/$f)
done
