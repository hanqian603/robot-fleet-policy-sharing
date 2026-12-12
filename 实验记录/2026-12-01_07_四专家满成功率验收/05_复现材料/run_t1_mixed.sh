#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1

for dependency in collect-recover-T1.exit collect-goal-T1.exit adapt-T1.exit collect-goal-T3.exit; do
    while [[ ! -f $dependency ]]; do sleep 5; done
done
test "$(cat collect-goal-T1.exit)" = 0
for layout in moving_table fixed_table; do
    dest="mixed-data/$layout/T1"
    mkdir -p "$dest"
    scripts=(training-data/"$layout"/T1/script-*.h5)
    demos=(policy-data/"$layout"/T1/goal-*.h5)
    corrections=(recovery-data/"$layout"/T1/recover-*.h5)
    test "${#demos[@]}" -ge 12
    test "${#corrections[@]}" -ge 12
    for file in "${scripts[@]:0:8}" "${demos[@]:0:16}" "${corrections[@]:0:16}"; do
        test -f "$file"
        ln -s -- "$(realpath "$file")" "$dest/$(basename "$file")"
    done
done
code=0
bash python-env.sh adapt_specialist.py 1 specialists-mixed --data mixed-data --updates 480 --interval 120 \
    > adapt-T1-mixed.log 2>&1 || code=$?
printf '%d\n' "$code" > adapt-T1-mixed.exit
test "$code" = 0
candidate=specialists-mixed/T1
sha256sum "$candidate/model.safetensors" "$candidate/action_head--checkpoint.pt" \
    "$candidate/proprio_projector--checkpoint.pt" "$candidate/dataset_statistics.json" \
    "$candidate/training.json" > gate-T1-mixed-weights.sha256
bash python-env.sh qualify_experts.py specialist gate-61100 --checkpoint specialists-mixed --tasks 1 \
    --seeds $(seq 61100 61119) > gate-T1-mixed.log 2>&1 || code=$?
if [[ $code == 0 ]]; then
    /workspace/venvs/mergevla/bin/python check_specialist_gate.py gate-61100 --tasks 1 --seed-start 61100 \
        > gate-T1-mixed-check.log 2>&1 || code=$?
fi
printf '%d\n' "$code" > gate-T1-mixed.exit
