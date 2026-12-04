#!/usr/bin/env bash
set -euo pipefail
run_dir=$1
reference_dir=$2
stage=$3
case "$stage" in v2|v3|v4) ;; *) exit 2 ;; esac
test_dir="$(cd "$(dirname "$0")" && pwd)"
project_root="$(cd "$test_dir/../.." && pwd)"
project_python="$project_root/envs/openwam-libero/bin/python"

run_pair() {
    local arm=$1 left right failed=0
    BOOK_GPU=${IDM_LEFT_GPU:-6} bash "$test_dir/run_book_r1.sh" eval_asymmetric_idm.py "$arm" \
        --run "$run_dir" --demos 0 1 > "$run_dir/test_${arm}_01.log" 2>&1 &
    left=$!
    BOOK_GPU=${IDM_RIGHT_GPU:-7} bash "$test_dir/run_book_r1.sh" eval_asymmetric_idm.py "$arm" \
        --run "$run_dir" --demos 2 3 > "$run_dir/test_${arm}_23.log" 2>&1 &
    right=$!
    wait "$left" || failed=1
    wait "$right" || failed=1
    return "$failed"
}

run_pair paired-eval
stride_rule=stride
if [[ "$stage" == v4 ]]; then stride_rule=stride-v4; fi
stride=$("$project_python" "$test_dir/decide_idm_overnight.py" "$stride_rule" "$run_dir" "$reference_dir")
if [[ "$stride" == RUN_8 ]]; then
    run_pair B2-FT-8
fi
"$project_python" "$test_dir/summarize_ft_book.py" "$run_dir" --reference-run "$reference_dir"
"$project_python" "$test_dir/decide_idm_overnight.py" "final-$stage" "$run_dir" "$reference_dir"
