#!/usr/bin/env bash
set -euo pipefail

root=shared-experts-20261204
exec 8>"$root/evaluation.lock"
flock -n 8

wait_success() {
    local receipt=$1
    while [[ ! -s $receipt ]]; do
        sleep 15
    done
    [[ $(< "$receipt") == 0 ]]
}

wait_success "$root/collect-all.exit"
exit_code=0
for variant in baseline frozen joint; do
    code=0
    if [[ $variant != baseline ]]; then
        wait_success "$root/logs/train-$variant.exit" || code=2
    fi
    if [[ $code == 0 ]]; then
        bash python-env.sh -B "$root/evaluate_shared_experts.py" "$variant" \
            > "$root/logs/evaluate-$variant.log" 2>&1 || code=$?
    fi
    printf '%s\n' "$code" > "$root/logs/evaluate-$variant.exit"
    if [[ $code != 0 ]]; then
        exit_code=1
    fi
done
printf '%s\n' "$exit_code" > "$root/evaluate-all.exit"
exit "$exit_code"
