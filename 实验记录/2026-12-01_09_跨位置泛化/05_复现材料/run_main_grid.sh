#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
export HF_HUB_OFFLINE=1

usage() {
    printf '%s\n' 'Usage: bash run_main_grid.sh [--multistation CHECKPOINT_ROOT]' \
        'Run from /workspace/outputs/cross-station-generalization-20261201 inside the container.' \
        'Optional CHECKPOINT_ROOT contains matching nine-station-trained T1, T2, T3, and T4 exports.'
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

multistation=()
case $# in
    0) ;;
    1) [[ $1 == --help || $1 == -h ]] || { usage >&2; exit 2; }
       usage
       exit 0 ;;
    2) [[ $1 == --multistation && -n $2 ]] || { usage >&2; exit 2; }
       multistation=(--multistation "$2") ;;
    *) usage >&2; exit 2 ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(pwd -P)
run="$root/main-grid"
logs="$run/logs"
out="$run/results"
qualified="$root/qualified-models.json"
seed_manifest="$root/cross_station_seeds.json"
[[ -f $seed_manifest ]] || fail "Missing experiment seed manifest at $seed_manifest"
[[ ! -L $run && ! -L $logs && ! -L $out && ! -L $run/merges ]] || fail 'The run and output directories must be local to this experiment.'
mkdir -p -- "$logs"
exec 9>>"$run/run.lock"
flock -n 9 || fail "Another main-grid launcher is active under $run"

python_env=(bash "$script_dir/python-env.sh")

run_logged() {
    local stage=$1 code=0
    shift
    printf '\n%s\n' "$(date -u +%FT%TZ) $stage" >> "$logs/$stage.log"
    printf '%s\n' "$stage (log: $logs/$stage.log)"
    "$@" >> "$logs/$stage.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$logs/$stage.exit.pending"
    mv -f -- "$logs/$stage.exit.pending" "$logs/$stage.exit"
    return "$code"
}

check_gate() {
    local scratch source
    scratch=$(mktemp -d "$run/.gate.XXXXXXXX") || return
    for source in "$root"/gate-* "$root/experts" "$root/repaired-experts" "$root/alternate-expert" "$root/aligned-experts" "$root/phase-experts"; do
        [[ -d $source ]] || continue
        ln -s -- "$source" "$scratch/${source##*/}" || return
    done
    ln -s -- "$seed_manifest" "$scratch/cross_station_seeds.json" || return
    (cd -- "$scratch" && "${python_env[@]}" "$script_dir/check_main_ready.py") || return $?
    # Publish a complete gate receipt. A second producer cannot replace it.
    if ! ln -T -- "$scratch/qualified-models.json" "$qualified"; then
        cmp -- "$scratch/qualified-models.json" "$qualified" || return 1
    fi
}

if [[ ! -f $qualified ]]; then
    run_logged qualification check_gate
fi
run_logged stage-inputs "${python_env[@]}" "$script_dir/stage_main_inputs.py" \
    --qualified "$qualified" --seed-manifest "$seed_manifest" --output "$run" "${multistation[@]}"

# The formal seed manifest is passed to an evaluator only after the gate succeeds.
inputs="$run/inputs"
experts="$inputs/experts"
goal_base="$inputs/goal/checkpoint-links/Pretrained-VLM"
original_base="$inputs/original/checkpoint-links/Pretrained-VLM"
seed_manifest="$inputs/cross_station_seeds.json"
mkdir -p -- "$run/merges"

merged_checkpoint() {
    local folder=$1 kind=$2 file
    local -a candidates
    if [[ $kind == mean ]]; then
        candidates=("$folder/dual/mean")
    else
        candidates=("$folder/dual"/merged_*)
    fi
    [[ ${#candidates[@]} == 1 && -d ${candidates[0]} ]] || fail "Unexpected $kind merge output in $folder"
    for file in config.json dataset_statistics.json action_head--checkpoint.pt proprio_projector--checkpoint.pt; do
        [[ -s ${candidates[0]}/$file ]] || fail "Missing checkpoint file ${candidates[0]}/$file"
    done
    if [[ $kind == native ]]; then
        [[ -s ${candidates[0]}/task2idx.pt ]] || fail "Missing task mapping in ${candidates[0]}"
    fi
    printf '%s\n' "${candidates[0]}"
}

build_merge() {
    local name=$1 kind=$2 base_workdir=$3 final attempt checkpoint
    final="$run/merges/$name"
    [[ ! -L $final ]] || fail "Merge output cannot be a symlink: $final"
    if [[ -d $final ]]; then
        [[ -f $final/complete && -f $final/weights.sha256 ]] || fail "Missing merge receipt under $final"
        checkpoint=$(merged_checkpoint "$final" "$kind")
        (cd -- "$checkpoint" && sha256sum -c "$final/weights.sha256") >> "$logs/$name.log"
        printf '%s\n' "Verified completed merge $final"
        return
    fi

    attempt=$(mktemp -d "$run/merges/.$name.XXXXXXXX")
    (
        cd -- "$base_workdir"
        run_logged "$name" "${python_env[@]}" "$script_dir/merge_stations.py" dual "$kind" \
            --experts "$experts" --output "$attempt"
    )
    checkpoint=$(merged_checkpoint "$attempt" "$kind")
    (
        cd -- "$checkpoint"
        models=(model*.safetensors pytorch_model*.bin)
        [[ ${#models[@]} -gt 0 ]] || fail "Missing model tensors in $checkpoint"
        sha256sum -- "${models[@]}" *.pt dataset_statistics.json > "$attempt/weights.sha256"
    )
    printf '0\n' > "$attempt/complete"
    mv -T -- "$attempt" "$final"
}

build_merge goal-mean mean "$inputs/goal"
build_merge goal-native native "$inputs/goal"
build_merge original-native native "$inputs/original"

mean=$(merged_checkpoint "$run/merges/goal-mean" mean)
goal_native=$(merged_checkpoint "$run/merges/goal-native" native)
original_native=$(merged_checkpoint "$run/merges/original-native" native)

evaluate() {
    local method=$1 checkpoint=$2 base=$3
    run_logged "eval-$method" "${python_env[@]}" "$script_dir/cross_station_eval.py" "$method" \
        --checkpoint "$checkpoint" --reconstruction-base "$base" --out "$out" \
        --seed-manifest "$seed_manifest" --tasks 1 2 3 4 --reference-code "$script_dir"
}

evaluate independent "$experts/dual" "$goal_base"
evaluate merged_goal_base "$goal_native" "$goal_base"
evaluate mean "$mean" "$goal_base"
evaluate original_base "$original_native" "$original_base"
if ((${#multistation[@]})); then
    evaluate multistation "$run/multistation-inputs" "$goal_base"
elif [[ ! -f $logs/eval-multistation.exit || $(< "$logs/eval-multistation.exit") != 0 ]]; then
    printf '%s\n' 'Multistation control pending. Supply a matching trained checkpoint root with --multistation.'
fi
printf '%s\n' "Completed evaluations are in $out"
