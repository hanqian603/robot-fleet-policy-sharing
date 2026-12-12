#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
code=0
bash python-env.sh adapt_specialist.py 4 aligned-experts --base experts/dual/T4 --base-key T4 \
    --data repair-data-T4 --updates 360 --interval 120 --lr-scale .55 --fixed-grasp-focus \
    --match-vision-preprocess --dev-seeds $(seq 63140 63145) > train-T4-aligned.log 2>&1 || code=$?
printf '%d\n' "$code" > train-T4-aligned.exit
test "$code" = 0
checkpoint=aligned-experts/T4
sha256sum "$checkpoint/model.safetensors" "$checkpoint/action_head--checkpoint.pt" \
    "$checkpoint/proprio_projector--checkpoint.pt" "$checkpoint/dataset_statistics.json" \
    "$checkpoint/training.json" > gate-T4-aligned-weights.sha256
bash python-env.sh qualify_experts.py specialist gate-63470 --checkpoint aligned-experts \
    --tasks 4 --seeds $(seq 63470 63489) > gate-T4-aligned.log 2>&1
code=0
/workspace/venvs/mergevla/bin/python check_specialist_gate.py gate-63470 --seed-start 63470 \
    --minimum-successes 18 --tasks 4 > gate-T4-aligned-check.log 2>&1 || code=$?
printf '%d\n' "$code" > gate-T4-aligned.exit
