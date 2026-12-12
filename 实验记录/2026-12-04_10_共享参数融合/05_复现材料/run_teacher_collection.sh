#!/usr/bin/env bash
set -euo pipefail

root=shared-experts-20261204
mkdir -p "$root/logs"
exec 8>"$root/teacher-collection.lock"
flock -n 8

workers=()
for task in 1 2 3 4; do
    (
        code=0
        bash python-env.sh -B "$root/collect_shared_expert_demos.py" "$task" \
            > "$root/logs/collect-T$task.log" 2>&1 || code=$?
        printf '%s\n' "$code" > "$root/logs/collect-T$task.exit"
        exit "$code"
    ) &
    workers+=("$!")
done
code=0
for worker in "${workers[@]}"; do
    wait "$worker" || code=1
done
printf '%s\n' "$code" > "$root/collect-all.exit.pending"
mv -T -- "$root/collect-all.exit.pending" "$root/collect-all.exit"
exit "$code"
