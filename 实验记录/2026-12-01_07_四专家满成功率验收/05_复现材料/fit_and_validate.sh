#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1

name=$1
task=$2
data=$3
seed_start=$4
updates=$5
interval=$6
shift 6
test "$seed_start" -ge 61200
candidate_root="specialists-$name"
code=0
bash python-env.sh adapt_specialist.py "$task" "$candidate_root" --data "$data" \
    --updates "$updates" --interval "$interval" "$@" > "adapt-T$task-$name.log" 2>&1 || code=$?
printf '%d\n' "$code" > "adapt-T$task-$name.exit"
test "$code" = 0
candidate="$candidate_root/T$task"
sha256sum "$candidate/model.safetensors" "$candidate/action_head--checkpoint.pt" \
    "$candidate/proprio_projector--checkpoint.pt" "$candidate/dataset_statistics.json" \
    "$candidate/training.json" > "gate-T$task-$name-weights.sha256"
bash python-env.sh qualify_experts.py specialist "gate-$seed_start" --checkpoint "$candidate_root" \
    --tasks "$task" --seeds $(seq "$seed_start" "$((seed_start + 19))") > "gate-T$task-$name.log" 2>&1 || code=$?
if [[ $code == 0 ]]; then
    /workspace/venvs/mergevla/bin/python check_specialist_gate.py "gate-$seed_start" --tasks "$task" \
        --seed-start "$seed_start" > "gate-T$task-$name-check.log" 2>&1 || code=$?
fi
printf '%d\n' "$code" > "gate-T$task-$name.exit"
