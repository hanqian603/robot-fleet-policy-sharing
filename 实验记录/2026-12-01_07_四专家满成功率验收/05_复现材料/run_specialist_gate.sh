#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
seed_start=61000
for task in 1 2 4 3; do
    while [[ ! -f adapt-T$task.exit ]]; do sleep 5; done
    if [[ $(cat "adapt-T$task.exit") != 0 ]]; then
        printf '%s\n' 'training-failed' > "gate-T$task.exit"
        continue
    fi
    candidate="specialists/T$task"
    sha256sum "$candidate/model.safetensors" "$candidate/action_head--checkpoint.pt" \
        "$candidate/proprio_projector--checkpoint.pt" "$candidate/dataset_statistics.json" \
        "$candidate/training.json" > "gate-T$task-weights.sha256"
    code=0
    bash python-env.sh qualify_experts.py specialist gate-61000 --checkpoint specialists --tasks "$task" \
        --seeds $(seq "$seed_start" "$((seed_start + 19))") > "gate-T$task.log" 2>&1 || code=$?
    if [[ $code == 0 ]]; then
        /workspace/venvs/mergevla/bin/python check_specialist_gate.py gate-61000 --tasks "$task" \
            > "gate-T$task-check.log" 2>&1 || code=$?
    fi
    printf '%d\n' "$code" > "gate-T$task.exit"
done
