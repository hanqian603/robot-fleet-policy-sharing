#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
test "$(cat train-all.exit)" = 0
test "$(cat eval-first.exit)" = 0
run() {
  local name=$1
  shift
  "$@" > "$name.log" 2>&1 && printf '0\n' > "$name.exit" || {
    local status=$?
    printf '%s\n' "$status" > "$name.exit"
    return "$status"
  }
}
while ! test -f main-independent.exit; do sleep 5; done
test "$(cat main-independent.exit)" = 0
for camera in dual wrist; do
  if [[ "$camera" == dual ]]; then
    while ! test -f merge-dual.exit; do sleep 5; done
    test "$(cat merge-dual.exit)" = 0
    while ! test -f main-merged-dual.exit; do sleep 5; done
    test "$(cat main-merged-dual.exit)" = 0
  else
    run merge-wrist python -u merge_stations.py wrist native
    run main-merged-wrist python -u eval_stations.py merged --camera wrist
  fi
done
while ! test -f merge-mean.exit; do sleep 5; done
test "$(cat merge-mean.exit)" = 0
run ablation-mean python -u eval_stations.py mean
run ablation-router python -u eval_stations.py router
