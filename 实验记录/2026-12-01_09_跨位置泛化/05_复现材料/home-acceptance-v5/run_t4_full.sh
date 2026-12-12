#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

result=home-acceptance-v5/T4
export HF_HUB_OFFLINE=1
trap 'printf "%s\n" "$?" > "$result/screen-driver.exit"' EXIT
while [[ ! -f "$result/collect-full.exit" ]]; do sleep 5; done
[[ $(<"$result/collect-full.exit") == 0 ]]

while [[ ! -f "$result/collect-native.exit" ]]; do
    native=("$result"/native-demos/fixed_table/T4/goal-*.h5)
    if ((${#native[@]} >= 8)); then break; fi
    sleep 5
done

moving=(repair-data-T4/moving_table/T4/*.h5)
fixed=("$result"/full-demos/fixed_table/T4/script-*.h5)
native=("$result"/native-demos/fixed_table/T4/goal-*.h5)
native=("${native[@]:0:8}")
[[ ${#moving[@]} == 40 && ${#fixed[@]} == 48 ]]
mkdir -p "$result/data/"{moving_table,fixed_table}/T4
for source in "${moving[@]}"; do
    ln -s -- "$(realpath -- "$source")" "$result/data/moving_table/T4/"
done
for source in "${fixed[@]}" "${native[@]}"; do
    ln -s -- "$(realpath -- "$source")" "$result/data/fixed_table/T4/"
done
printf 'Training data moving=%s full fixed=%s native fixed=%s\n' "${#moving[@]}" "${#fixed[@]}" "${#native[@]}"
bash python-env.sh -B home-acceptance-v5/train_t4_full.py 4 "$result/screen-model" \
    --base repaired-experts/T4 --base-key T4 --data "$result/data" \
    --updates 240 --interval 120 --lr-scale .30 --dev-seeds 65440 65441 65442 65443 65444 65445 \
    > "$result/screen.log" 2>&1

ret=0
checkpoint=$(python3 - "$result/screen-model/T4/training.json" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("home-acceptance-v5")))
from train_t4_full import can_qualify
metadata = json.loads(Path(sys.argv[1]).read_text())
if not can_qualify(metadata["selected"]["details"]):
    raise SystemExit(2)
print(Path(metadata["selected_checkpoint"]).parent)
PY
 ) || ret=$?
if ((ret == 2)); then
    printf '%s\n' screen_below_gate > "$result/outcome.txt"
    exit 0
fi
((ret == 0))

bash python-env.sh -B qualify_experts.py specialist "$result/development-65440" \
    --checkpoint "$checkpoint" --tasks 4 --seeds $(seq 65440 65459) > "$result/development.log" 2>&1
ret=0
bash python-env.sh -B check_specialist_gate.py "$result/development-65440" \
    --tasks 4 --seed-start 65440 --minimum-successes 18 > "$result/development-check.log" 2>&1 || ret=$?
if ((ret == 2)); then printf '%s\n' development_below_gate > "$result/outcome.txt"; exit 0; fi
((ret == 0))

sha256sum "$checkpoint/T4/"{model.safetensors,action_head--checkpoint.pt,proprio_projector--checkpoint.pt,dataset_statistics.json,config.json} > "$result/frozen-weights.sha256"
bash python-env.sh -B qualify_experts.py specialist "$result/gate-65740" \
    --checkpoint "$checkpoint" --tasks 4 --seeds $(seq 65740 65759) > "$result/gate.log" 2>&1
sha256sum -c "$result/frozen-weights.sha256" > "$result/weight-check.log"
ret=0
bash python-env.sh -B check_specialist_gate.py "$result/gate-65740" \
    --tasks 4 --seed-start 65740 --minimum-successes 18 > "$result/gate-check.log" 2>&1 || ret=$?
case $ret in
    0) printf '%s\n' passed > "$result/outcome.txt" ;;
    2) printf '%s\n' holdout_below_gate > "$result/outcome.txt" ;;
    *) exit "$ret" ;;
esac
