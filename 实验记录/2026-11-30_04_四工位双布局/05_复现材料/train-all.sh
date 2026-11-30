#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
for camera in dual wrist; do
  for task in 1 2 3 4; do
    test -f "experts/$camera/T$task/training.json" && continue
    python -u train_station.py "$task" "$camera" --steps 180 --batch 2 > "train-$camera-T$task.log" 2>&1
  done
done
