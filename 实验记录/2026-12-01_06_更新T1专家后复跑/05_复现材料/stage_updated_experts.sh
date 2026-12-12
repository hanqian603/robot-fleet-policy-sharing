#!/usr/bin/env bash
set -euo pipefail
project=/data/user2/mergevla
original="$project/outputs/four-stations-20261130-v1"
drawer="$project/outputs/four-stations-t1-20261130-v2"

stage() {
    local source=$1 dest=$2 file name target
    mkdir -p "$dest"
    for file in "$source"/*; do
        name=$(basename "$file")
        case "$name" in
            *.back.*|*.failed*) continue ;;
            *.safetensors|*.pt)
                target=$(readlink "$file" || true)
                if [[ -z "$target" ]]; then
                    target="/workspace/${file#"$project/"}"
                fi
                ln -s "$target" "$dest/$name"
                ;;
            *) cp -a "$file" "$dest/" ;;
        esac
    done
    printf '%s\t%s\n' "$dest" "$source" >> weight-inputs.tsv
}

printf 'staged_path\tsource_path\n' > weight-inputs.tsv
for code in stations.py eval_stations.py merge_stations.py summarize_results.py python-env.sh; do
    cp "$original/$code" .
done
stage "$original/checkpoint-links/Pretrained-VLM" "checkpoint-links/Pretrained-VLM"
stage "$drawer/drawer-student/checkpoint-480" "experts/dual/T1"
for task in T2 T3 T4; do
    stage "$original/experts/dual/$task" "experts/dual/$task"
done
for old in "$original"/fusion/wrist/merged_*; do
    stage "$old" "fusion/wrist/$(basename "$old")"
done
