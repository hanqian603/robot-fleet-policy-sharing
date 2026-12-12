#!/usr/bin/env bash
set -euo pipefail
source <(head -n 5 python-env.sh)
export PATH=/workspace/venvs/mergevla/bin:$PATH HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=2

run() {
    local stage=$1 code=0
    shift
    "$@" > "$stage.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$stage.exit"
    return "$code"
}

run eval-independent python -u eval_stations.py independent &
independent=$!
run merge-native python -u merge_stations.py dual native
run eval-merged python -u eval_stations.py merged &
merged=$!
run merge-average python -u merge_stations.py dual mean
wait "$independent"
run eval-average python -u eval_stations.py mean &
average=$!
wait "$merged"
run eval-wrist-original python -u eval_stations.py merged --camera wrist &
wrist=$!
wait "$average"
wait "$wrist"
run eval-router python -u eval_stations.py router
run summarize python -u summarize_results.py
run compare python -u compare_rerun.py ../four-stations-updated-expert-20261201/summaries/new-experts-rollouts.csv \
    summaries/new-experts-rollouts.csv before-after
