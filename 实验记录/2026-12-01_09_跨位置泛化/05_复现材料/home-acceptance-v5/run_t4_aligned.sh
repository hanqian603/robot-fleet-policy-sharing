#!/usr/bin/env bash
set -euo pipefail
result=home-acceptance-v5/T4
export HF_HUB_OFFLINE=1
trap 'printf "%s\n" "$?" > "$result/aligned-driver.exit"' EXIT
while [[ ! -f "$result/screen-driver.exit" ]]; do sleep 5; done
[[ $(<"$result/screen-driver.exit") == 0 ]]
if [[ $(<"$result/outcome.txt") == passed ]]; then exit 0; fi

# The same split, episodes, and optimization schedule isolate preprocessing.
bash python-env.sh -B home-acceptance-v5/train_t4_full.py 4 "$result/aligned-model" \
    --base repaired-experts/T4 --base-key T4 --data "$result/data" \
    --updates 240 --interval 120 --lr-scale .30 --match-vision-preprocess \
    --dev-seeds 65440 65441 65442 65443 65444 65445 > "$result/aligned.log" 2>&1
