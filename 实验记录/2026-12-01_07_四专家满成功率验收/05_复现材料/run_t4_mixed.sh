#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
while [[ ! -f collect-recover-T4.exit || ! -f adapt-T3.exit ]]; do sleep 5; done
mkdir -p t4-mixed/moving_table/T4 t4-mixed/fixed_table/T4
moving=(policy-data/moving_table/T4/goal-*.h5)
fixed=(training-data/fixed_table/T4/script-*.h5)
shopt -s nullglob
corrective=(recovery-data/fixed_table/T4/recover-*.h5)
test "${#moving[@]}" -ge 12
test "${#corrective[@]}" -ge 12
for f in "${moving[@]}"; do ln -s -- "$(realpath "$f")" "t4-mixed/moving_table/T4/$(basename "$f")"; done
for f in "${fixed[@]:0:8}" "${corrective[@]:0:16}"; do
    ln -s -- "$(realpath "$f")" "t4-mixed/fixed_table/T4/$(basename "$f")"
done
bash fit_and_validate.sh mixed-t4 4 t4-mixed 61500 360 120
