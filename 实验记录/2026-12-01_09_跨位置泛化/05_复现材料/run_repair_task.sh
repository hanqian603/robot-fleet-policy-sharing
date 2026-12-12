#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
prior=/workspace/outputs/expert-qualification-20261201
task=$1
key=T$task
dev_seed=$((63100 + 10*task))
gate_seed=$((63290 + 20*task))
data="repair-data-$key"
updates=480
interval=120
extra=()

wait_for() {
    while [[ ! -f "$1" ]]; do sleep 5; done
}

stage() {
    local source=$1 layout=$2 file target
    local destination="$data/$layout/$key"
    mkdir -p "$destination"
    shopt -s nullglob
    for file in "$source"/*.h5; do
        target="$destination/$(basename "$file")"
        ln -sfn -- "$(realpath "$file")" "$target"
    done
}

case "$task" in
    1)
        wait_for collect-T1.exit
        stage "$prior/preserve-moving/moving_table/T1" moving_table
        stage "$prior/preserve-moving/fixed_table/T1" fixed_table
        stage recovery-v2/moving_table/T1 moving_table
        stage recovery-v2/fixed_table/T1 fixed_table
        ;;
    2)
        wait_for collect-T2.exit
        stage "$prior/t2-recovery/moving_table/T2" moving_table
        stage "$prior/t2-recovery/fixed_table/T2" fixed_table
        stage recovery-v2/fixed_table/T2 fixed_table
        ;;
    4)
        wait_for collect-T4-moving.exit
        wait_for collect-T4-fixed.exit
        wait_for collect-T4-grasp.exit
        stage "$prior/t4-mixed/moving_table/T4" moving_table
        stage "$prior/t4-mixed/fixed_table/T4" fixed_table
        stage anchored-v2/moving_table/T4 moving_table
        stage recovery-v2/fixed_table/T4 fixed_table
        stage grasp-v2/fixed_table/T4 fixed_table
        updates=720
        interval=180
        extra=(--fixed-grasp-focus)
        ;;
    *) exit 1 ;;
esac

for layout in moving_table fixed_table; do
    count=$(find "$data/$layout/$key" -mindepth 1 -maxdepth 1 -name '*.h5' | wc -l)
    printf '%s %s %s demonstrations\n' "$key" "$layout" "$count"
    test "$count" -ge 12
done
code=0
bash python-env.sh adapt_specialist.py "$task" repaired-experts --base "experts/dual/$key" \
    --base-key "$key" --data "$data" --updates "$updates" --interval "$interval" \
    --lr-scale .55 --dev-seeds $(seq "$dev_seed" "$((dev_seed + 5))") "${extra[@]}" \
    > "train-$key.log" 2>&1 || code=$?
printf '%d\n' "$code" > "train-$key.exit"
test "$code" = 0

checkpoint="repaired-experts/$key"
sha256sum "$checkpoint/model.safetensors" "$checkpoint/action_head--checkpoint.pt" \
    "$checkpoint/proprio_projector--checkpoint.pt" "$checkpoint/dataset_statistics.json" \
    "$checkpoint/training.json" > "gate-$key-weights.sha256"
bash python-env.sh qualify_experts.py specialist "gate-$gate_seed" --checkpoint repaired-experts \
    --tasks "$task" --seeds $(seq "$gate_seed" "$((gate_seed + 19))") > "gate-$key-repaired.log" 2>&1
code=0
/workspace/venvs/mergevla/bin/python check_specialist_gate.py "gate-$gate_seed" \
    --tasks "$task" --seed-start "$gate_seed" --minimum-successes 18 > "gate-$key-repaired-check.log" 2>&1 || code=$?
printf '%d\n' "$code" > "gate-$key-repaired.exit"
