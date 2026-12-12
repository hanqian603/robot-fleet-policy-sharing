#!/usr/bin/env bash
set -euo pipefail
source <(head -n 5 python-env.sh)
export PATH=/workspace/venvs/mergevla/bin:$PATH HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=2

wait_for() {
    while [[ ! -f $1 ]]; do sleep 5; done
}

retry() {
    local original=$1 code=0
    shift
    if [[ $(cat "$original.exit") == 0 ]]; then
        return 0
    fi
    "$@" > "$original-resumed.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$original-resumed.exit"
    return "$code"
}

# Free capacity for another two-backbone initialization.
wait_for eval-average.exit
wait_for eval-wrist-original.exit
retry eval-merged python -u eval_stations.py merged

wait_for run-all.exit
retry eval-independent python -u eval_stations.py independent
retry eval-average python -u eval_stations.py mean
retry eval-router python -u eval_stations.py router
retry eval-wrist-original python -u eval_stations.py merged --camera wrist
python -u summarize_results.py > summarize-resumed.log 2>&1
python3 compare_rerun.py ../four-stations-20261130-v1/summaries/new-experts-rollouts.csv \
    summaries/new-experts-rollouts.csv before-after > compare-resumed.log 2>&1
