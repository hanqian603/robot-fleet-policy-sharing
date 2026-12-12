#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
while [[ ! -f collect-recover-T2.exit || ! -f adapt-T1-preserve-moving.exit ]]; do sleep 5; done
code=0
bash python-env.sh collect_home_demos.py recover 3 --checkpoint specialists-policy/T3 --checkpoint-key T3 \
    --layouts moving_table --out recovery-data --count 16 --attempts 55 --start 57000 \
    > collect-recover-T3.log 2>&1 || code=$?
printf '%d\n' "$code" > collect-recover-T3.exit
mkdir -p t3-recovery/moving_table/T3 t3-recovery/fixed_table/T3
shopt -s nullglob
for layout in moving_table fixed_table; do
    demos=(policy-data/"$layout"/T3/goal-*.h5)
    additions=(recovery-data/"$layout"/T3/recover-*.h5)
    if [[ $layout == moving_table ]]; then test "${#additions[@]}" -ge 12; fi
    for f in "${demos[@]}" "${additions[@]}"; do
        ln -s -- "$(realpath "$f")" "t3-recovery/$layout/T3/$(basename "$f")"
    done
done
while [[ ! -f adapt-T4-mixed-t4.exit && ! -f run-t4-mixed.exit ]]; do sleep 5; done
while [[ ! -f adapt-T2-corrective.exit && ! -f run-t2-recovery.exit ]]; do sleep 5; done
bash fit_and_validate.sh corrective 3 t3-recovery 61600 240 120 --base specialists-policy/T3 --base-key T3
