#!/usr/bin/env bash
set -euo pipefail

root=shared-experts-20261204
mkdir -p "$root/logs"
exec 8>"$root/training.lock"
flock -n 8

while [[ ! -f "$root/collect-all.exit" ]]; do
    sleep 10
done
[[ $(cat "$root/collect-all.exit") == 0 ]]

result=0
for variant in frozen joint; do
    if [[ -f "$root/$variant/selected/manifest.json" ]]; then
        printf '0\n' > "$root/logs/train-$variant.exit"
        continue
    fi
    code=0
    HF_HUB_OFFLINE=1 bash python-env.sh -B "$root/train_shared_experts.py" "$variant" "$root/$variant" "$@" \
        > "$root/logs/train-$variant.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$root/logs/train-$variant.exit.pending"
    mv -T -- "$root/logs/train-$variant.exit.pending" "$root/logs/train-$variant.exit"
    if [[ "$code" != 0 ]]; then
        result=1
    fi
done
exit "$result"
