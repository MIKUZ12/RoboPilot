#!/usr/bin/env bash
set -eu
out=$1
test -s "$out/rh8_smoke.json"
date -u +%FT%TZ > "$out/full_started_utc"
readarray -t cards < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v need="$(bash tests/run_vta_tracks.sh -c 'import json,sys;print(int(json.load(open(sys.argv[1]))["peak_GiB"]*1024)+4096)' "$out/rh8_smoke.json")" '$2>=need {print $1}')
(( ${#cards[@]} > 0 ))
printf '%s\n' "${cards[@]}" > "$out/full_gpus"
pids=()
for shard in "${!cards[@]}";do
  CUDA_VISIBLE_DEVICES="${cards[shard]}" bash tests/run_vta_tracks.sh tests/rollout_v05_rh8.py "$out" "$shard" "${#cards[@]}" > "$out/full_$shard.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1;done
(( rc == 0 )) || exit 1
date -u +%FT%TZ > "$out/full_ended_utc"
CUDA_VISIBLE_DEVICES='' bash tests/run_vta_tracks.sh tests/report_v05_rh8.py "$out" > "$out/summary.log" 2>&1
