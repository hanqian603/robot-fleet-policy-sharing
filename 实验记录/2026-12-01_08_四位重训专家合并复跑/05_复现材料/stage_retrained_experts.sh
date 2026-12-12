#!/usr/bin/env bash
set -euo pipefail
project=/data/user2/mergevla
previous="$project/outputs/four-stations-updated-expert-20261201"
qualification="$project/outputs/expert-qualification-20261201"

stage() {
    local source=$1 dest=$2 file name target
    mkdir -p "$dest"
    for file in "$source"/*; do
        [[ -f $file || -L $file ]] || continue
        name=$(basename "$file")
        if [[ $name == *.back.* || $name == *.failed* ]]; then continue; fi
        if [[ -L $file ]]; then
            ln -sfn -- "$(readlink "$file")" "$dest/$name"
            continue
        fi
        case "$name" in
            *.safetensors|*.pt)
                target="/workspace/${file#"$project/"}"
                ln -sfn -- "$target" "$dest/$name"
                ;;
            *) cp "$file" "$dest/" ;;
        esac
    done
    printf '%s\t%s\n' "$dest" "$source" >> weight-inputs.tsv
}

printf 'staged_path\tsource_path\n' > weight-inputs.tsv
stage "$previous/checkpoint-links/Pretrained-VLM" checkpoint-links/Pretrained-VLM
stage "$qualification/specialists-preserve-moving/T1" experts/dual/T1
stage "$qualification/specialists/T2" experts/dual/T2
stage "$qualification/specialists-policy/T3" experts/dual/T3
stage "$qualification/specialists-mixed-t4/T4" experts/dual/T4
for old in "$previous"/fusion/wrist/merged_*; do stage "$old" "fusion/wrist/$(basename "$old")"; done
(
    cd "$qualification"
    for receipt in gate-T1-preserve-moving-weights.sha256 gate-T2-weights.sha256 \
        gate-T3-policy-weights-after.sha256 gate-T4-mixed-t4-weights.sha256; do
        sha256sum -c "$receipt"
    done
) > weight-identity.log
python3 - <<'PY'
import json
from pathlib import Path
for task, steps in enumerate((360, 240, 120, 120), 1):
    path = Path(f"experts/dual/T{task}")
    meta = json.loads((path / "training.json").read_text())
    stats = json.loads((path / "dataset_statistics.json").read_text())
    assert (meta["task"], meta["selected"]["step"], meta["horizon"]) == (task, steps, 8)
    assert (meta["proprio_format"], meta["action_format"]) == ("libero_goal", "physical_motion")
    assert set(stats) == {f"T{task}"}
    print(f"T{task}: {steps} updates, native Goal proprioception, physical motion actions")
PY
