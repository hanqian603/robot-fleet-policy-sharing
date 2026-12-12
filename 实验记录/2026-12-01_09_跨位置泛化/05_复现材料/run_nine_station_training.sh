#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

root=multistation-direct
base=weights/goal
python=/workspace/venvs/mergevla/bin/python
mkdir -p "$root/logs" "$root/models"
exec 8>"$root/train.lock"
flock -n 8

write_exit() {
    printf '%s\n' "$2" > "$1.tmp"
    mv -f -- "$1.tmp" "$1"
}

trap 'write_exit "$root/logs/train-all.exit" "$?"' EXIT
rm -f -- "$root/logs/train-all.exit"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD:/workspace/MergeVLA/fusion_bench:/workspace/MergeVLA:/workspace/LIBERO"
if [[ ${EGL_DEVICE_ID+x} && -z $EGL_DEVICE_ID ]]; then unset EGL_DEVICE_ID; fi

sources=(
    "$root/adapt_specialist.py"
    "$root/run_nine_station_training.sh"
    qualify_experts.py
    stations.py
    "$base/model.safetensors"
    "$base/action_head--checkpoint.pt"
    "$base/proprio_projector--checkpoint.pt"
    "$base/dataset_statistics.json"
)
if [[ -f $root/source.sha256 ]]; then
    sha256sum --quiet --check "$root/source.sha256"
else
    sha256sum "${sources[@]}" > "$root/source.sha256.tmp"
    mv -T -- "$root/source.sha256.tmp" "$root/source.sha256"
fi

task_ready() {
    local key=$1 station layout receipt
    local -a episodes
    for station in {1..9}; do
        receipt="$root/logs/collect-$key-S$station.exit"
        [[ -f $receipt && $(< "$receipt") == 0 ]] || return 1
        for layout in moving_table fixed_table; do
            episodes=("$root/cells/S$station/$layout/$key"/script-*.h5)
            [[ ${#episodes[@]} == 16 ]] || return 1
        done
    done
}

freeze_export() {
    local folder=$1
    (
        cd "$folder"
        test -s model.safetensors
        test -s action_head--checkpoint.pt
        test -s proprio_projector--checkpoint.pt
        test -s dataset_statistics.json
        test -s config.json
        test -s training.json
        test -s development.jsonl
        test -s selected-adapter/adapter_model.safetensors
        find . -type f ! -name export.sha256 -print0 | sort -z | xargs -0 sha256sum > export.sha256
        sha256sum --quiet --check export.sha256
    )
}

for task in 1 2 3 4; do
    key=T$task
    model="$root/models/$key"
    if [[ -e $model ]]; then
        (cd "$model" && sha256sum --quiet --check export.sha256)
        write_exit "$root/logs/train-$key.exit" 0
        continue
    fi
    printf '%s Waiting for %s collection\n' "$(date -Is)" "$key"
    until task_ready "$key"; do sleep 20; done

    seed=$((76200 + 10 * (task - 1)))
    attempt=$(mktemp -d "$root/models/.$key-attempt-XXXXXX")
    log="$root/logs/train-$key-$(basename "$attempt" | awk -F- '{print $NF}').log"
    ln -sfn -- "$(basename "$log")" "$root/logs/train-$key.log"
    rm -f -- "$root/logs/train-$key.exit"
    printf '%s Training %s with development seeds %s and %s\n' "$(date -Is)" "$key" "$seed" "$((seed + 1))"
    args=( "$task" "$attempt" --base "$base" --base-key libero_goal --data "$root/cells"
        --nine-station --match-vision-preprocess --dev-seeds "$seed" "$((seed + 1))"
        --updates 960 --interval 480 --horizon 8 --batch 4 --lr-scale 1.0 )
    code=0
    if "$python" -Bu "$root/adapt_specialist.py" "${args[@]}" --validate-data-only > "$log" 2>&1 &&
        "$python" -Bu "$root/adapt_specialist.py" "${args[@]}" >> "$log" 2>&1; then
        cp -- "$root/source.sha256" "$attempt/$key/source.sha256"
        cp -- "$log" "$attempt/$key/training.log"
        freeze_export "$attempt/$key"
        mv -T -- "$attempt/$key" "$model"
        rmdir -- "$attempt"
    else
        code=$?
    fi
    write_exit "$root/logs/train-$key.exit" "$code"
    if ((code)); then exit "$code"; fi
    printf '%s Published %s\n' "$(date -Is)" "$model"
done
