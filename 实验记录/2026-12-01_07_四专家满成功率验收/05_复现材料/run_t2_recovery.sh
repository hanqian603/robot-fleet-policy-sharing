#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
while [[ ! -f adapt-T3-policy.exit ]]; do sleep 5; done
code=0
bash python-env.sh collect_home_demos.py goal-recovery 2 --prefix-checkpoint specialists/T2 \
    --layouts fixed_table --out recovery-data --count 20 --attempts 65 --start 56000 \
    > collect-recover-T2.log 2>&1 || code=$?
printf '%d\n' "$code" > collect-recover-T2.exit
mkdir -p t2-recovery/moving_table/T2 t2-recovery/fixed_table/T2
shopt -s nullglob
for layout in moving_table fixed_table; do
    demos=(training-data/"$layout"/T2/goal-*.h5)
    additions=(recovery-data/"$layout"/T2/goal-recovery-*.h5)
    if [[ $layout == fixed_table ]]; then test "${#additions[@]}" -ge 12; fi
    for f in "${demos[@]}" "${additions[@]}"; do
        ln -s -- "$(realpath "$f")" "t2-recovery/$layout/T2/$(basename "$f")"
    done
done
while [[ ! -f adapt-T1-preserve-moving.exit ]]; do sleep 5; done
bash fit_and_validate.sh corrective 2 t2-recovery 61400 240 120 --base specialists/T2 --base-key T2
