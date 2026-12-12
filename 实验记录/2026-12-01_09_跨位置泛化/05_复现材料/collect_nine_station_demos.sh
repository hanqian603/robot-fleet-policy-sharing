#!/usr/bin/env bash
set -euo pipefail

root=multistation-direct
mkdir -p "$root/logs" "$root/cells"
exec 8>"$root/collect.lock"
flock -n 8

export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:/workspace/MergeVLA/fusion_bench:/workspace/MergeVLA:/workspace/LIBERO"

status=0
for task in 1 2 3 4; do
    for station in {1..9}; do
        offset=$((3 * station - 15))
        seed=$((71000 + 128 * ((task - 1) * 9 + station - 1)))
        printf '%s %s %s %s\n' "$task" "$station" "$offset" "$seed"
    done
done | xargs -n 4 -P 6 bash -c '
    set -u
    task=$1 station=$2 offset=$3 seed=$4
    root=multistation-direct
    label="$root/logs/collect-T$task-S$station"
    if [[ -f $label.exit && $(< "$label.exit") == 0 ]]; then exit 0; fi
    /workspace/venvs/mergevla/bin/python -B -u collect_home_demos.py script "$task" \
        --out "$root/cells/S$station" --offset-cm="$offset" --count 16 --attempts 120 --start "$seed" \
        > "$label.log" 2>&1
    code=$?
    printf "%s\n" "$code" > "$label.exit"
    exit "$code"
' collect-cell || status=$?
printf '%s\n' "$status" > "$root/logs/collect-all.exit"
exit "$status"
