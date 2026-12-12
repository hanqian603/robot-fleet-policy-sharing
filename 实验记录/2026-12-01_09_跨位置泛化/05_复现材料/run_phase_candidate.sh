#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
shopt -s nullglob
task=$1
key=T$task
data="phase-data-$key"
base="repaired-experts/$key"

wait_for() {
    while [[ ! -f "$1" ]]; do sleep 5; done
}

stage() {
    local source=$1 layout=$2 pattern=$3 limit=$4 file
    local destination="$data/$layout/$key"
    local -a files=()
    for file in "$source"/$pattern; do files+=("$file"); done
    mkdir -p "$destination"
    for file in "${files[@]:0:limit}"; do
        ln -sfn -- "$(realpath "$file")" "$destination/$(basename "$file")"
    done
}

case "$task" in
    1)
        wait_for collect-T1-moving-distill.exit
        wait_for collect-T1-fixed-distill.exit
        seed=63610
        dev=63110
        updates=360
        lr=.40
        for layout in moving_table fixed_table; do
            new=(consolidate-v3/"$layout"/T1/goal-*.h5)
            test "${#new[@]}" -ge 24
            stage "consolidate-v3/$layout/T1" "$layout" 'goal-*.h5' 40
            stage "recovery-v2/$layout/T1" "$layout" 'recover-*.h5' 12
        done
        ;;
    4)
        wait_for collect-T4-transport.exit
        seed=63670
        dev=63140
        updates=480
        lr=.55
        new=(transport-v3/fixed_table/T4/transport-*.h5)
        if (("${#new[@]}" < 12)); then
            printf '%s\n' "Only ${#new[@]} usable verified-lift transport corrections"
            exit 3
        fi
        stage repair-data-T4/moving_table/T4 moving_table '*.h5' 60
        stage grasp-v2/fixed_table/T4 fixed_table 'recover-*.h5' 20
        stage transport-v3/fixed_table/T4 fixed_table 'transport-*.h5' 30
        stage /workspace/outputs/expert-qualification-20261201/training-data/fixed_table/T4 fixed_table 'script-*.h5' 8
        ;;
    *) exit 1 ;;
esac

for layout in moving_table fixed_table; do
    count=$(find "$data/$layout/$key" -mindepth 1 -maxdepth 1 -name '*.h5' | wc -l)
    printf '%s %s %s demonstrations\n' "$key" "$layout" "$count"
    test "$count" -ge 12
done
code=0
bash python-env.sh adapt_specialist.py "$task" phase-experts --base "$base" --base-key "$key" \
    --data "$data" --updates "$updates" --interval 120 --lr-scale "$lr" \
    --dev-seeds $(seq "$dev" "$((dev+5))") > "train-$key-phase.log" 2>&1 || code=$?
printf '%s\n' "$code" > "train-$key-phase.exit"
test "$code" = 0

checkpoint="phase-experts/$key"
sha256sum "$checkpoint/model.safetensors" "$checkpoint/action_head--checkpoint.pt" \
    "$checkpoint/proprio_projector--checkpoint.pt" "$checkpoint/dataset_statistics.json" \
    "$checkpoint/training.json" > "gate-$key-phase-weights.sha256"
bash python-env.sh qualify_experts.py specialist "gate-$seed" --checkpoint phase-experts \
    --tasks "$task" --seeds $(seq "$seed" "$((seed+19))") > "gate-$key-phase.log" 2>&1
code=0
/workspace/venvs/mergevla/bin/python check_specialist_gate.py "gate-$seed" \
    --seed-start "$seed" --tasks "$task" --minimum-successes 18 > "gate-$key-phase-check.log" 2>&1 || code=$?
printf '%s\n' "$code" > "gate-$key-phase.exit"
