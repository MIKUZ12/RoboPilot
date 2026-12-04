#!/usr/bin/env bash
set -euo pipefail

data=$(realpath "$1")
test -f "$data/train_manifest.json"
driver=tests/train_wan_robomaster_canonical.py
run=(bash tests/run_vta_tracks.sh)
smoke="$data/smoke_80"
formal="$data/formal_2000"
mkdir "$smoke"

"${run[@]}" "$driver" "$data" "$smoke" setup > "$smoke/setup.log" 2>&1
"${run[@]}" "$driver" "$data" "$smoke" probe --step 0 > "$smoke/baseline.log" 2>&1
"${run[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 "$driver" "$data" "$smoke" train \
    > "$smoke/train.log" 2>&1
"${run[@]}" "$driver" "$data" "$smoke" probe --step 80 > "$smoke/probe_after.log" 2>&1
"${run[@]}" "$driver" "$data" "$smoke" gate > "$smoke/decision.log" 2>&1

mkdir "$formal"
"${run[@]}" "$driver" "$data" "$formal" setup --steps 2000 > "$formal/setup.log" 2>&1
"${run[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 "$driver" "$data" "$formal" train --steps 2000 \
    > "$formal/train.log" 2>&1
