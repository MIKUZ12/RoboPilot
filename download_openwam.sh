#!/usr/bin/env bash
set -euo pipefail

project_root="/ML-vePFS/novel_rd/jesse"
ckpt_dir="$project_root/ckpt"
frontend_dir="$ckpt_dir/lingbot-va-base"
# Mixed-CF64k 的 release_metadata.json 指定的前端版本。
frontend_revision="68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c"

mkdir -p -- "$ckpt_dir" "$project_root/dataset"

hf download OpenWAM-Stanford/OpenWAM-IDM-Mixed-CF64k \
    --local-dir "$ckpt_dir/OpenWAM-IDM-Mixed-CF64k"

for component in vae text_encoder tokenizer; do
    hf download robbyant/lingbot-va-base \
        --revision "$frontend_revision" \
        --include "$component/*" \
        --local-dir "$frontend_dir"
done

printf '权重目录  %s\n' "$ckpt_dir"
