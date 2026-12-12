#!/usr/bin/env bash
set -euo pipefail
project=/data/user2/mergevla
source_dir="$project/outputs/expert-qualification-20261201/weights/goal"
work=goal-base
base="$work/checkpoint-links/Pretrained-VLM"
mkdir -p "$base"
for file in "$source_dir"/*; do
    [[ -f $file || -L $file ]] || continue
    name=$(basename "$file")
    if [[ $name == *.back.* ]]; then continue; fi
    if [[ -L $file ]]; then
        ln -sfn -- "$(readlink "$file")" "$base/$name"
    elif [[ $name == *.safetensors ]]; then
        ln -sfn -- "/workspace/${file#"$project/"}" "$base/$name"
    else
        cp "$file" "$base/"
    fi
done
for code in stations.py eval_stations.py merge_stations.py summarize_results.py python-env.sh; do
    cp "$code" "$work/$code"
done
ln -sfn ../experts "$work/experts"
printf '%s\n' "$source_dir" > "$work/base-source.txt"
