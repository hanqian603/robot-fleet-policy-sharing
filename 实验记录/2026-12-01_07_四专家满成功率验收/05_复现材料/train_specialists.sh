#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
for task in 1 2 4 3; do
    teacher=script
    updates=960
    interval=240
    if [[ $task == 2 ]]; then
        teacher=goal
        updates=480
        interval=120
    fi
    status="collect-$teacher-T$task.exit"
    while [[ ! -f $status ]]; do sleep 5; done
    if [[ $(cat "$status") != 0 ]]; then
        printf '%s\n' 'collection-failed' > "adapt-T$task.exit"
        continue
    fi
    code=0
    bash python-env.sh adapt_specialist.py "$task" specialists --updates "$updates" --interval "$interval" \
        > "adapt-T$task.log" 2>&1 || code=$?
    printf '%d\n' "$code" > "adapt-T$task.exit"
done
