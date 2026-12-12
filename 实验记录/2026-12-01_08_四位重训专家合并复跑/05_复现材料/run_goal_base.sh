#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1

run() {
    local stage=$1 code=0
    shift
    "$@" > "$stage.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$stage.exit"
    return "$code"
}

if [[ ! -f merge-goal.exit ]]; then
    run merge-goal bash python-env.sh merge_stations.py dual native
fi
test "$(cat merge-goal.exit)" = 0
run eval-goal bash python-env.sh eval_stations.py merged
run summarize-goal bash python-env.sh summarize_results.py --methods dual/merged
