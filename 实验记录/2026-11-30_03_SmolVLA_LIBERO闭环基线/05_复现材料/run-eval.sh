#!/usr/bin/env bash
set -euo pipefail
source ./eval-env.sh
mode="$1"
case "$mode" in
  smoke) episodes=1 ;;
  baseline) episodes=10 ;;
  *) exit 64 ;;
esac
batch_size=1
model="$run/checkpoint/a24f1f380461b665158d52acd140152c79e8b36d"
rename='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
exec /usr/bin/time -v -o "$run/$mode-time.txt" \
  "$python" -u -m lerobot.scripts.lerobot_eval \
  --policy.path="$model" --policy.device=cuda \
  --rename_map="$rename" \
  --env.type=libero --env.task=libero_spatial,libero_object --env.task_ids='[0]' \
  --env.fps=20 --env.control_mode=relative --env.init_states=true --env.hard_reset=true \
  --env.max_parallel_tasks=1 --eval.batch_size="$batch_size" --eval.n_episodes="$episodes" \
  --eval.use_async_envs=false --seed=7 --output_dir="$run/$mode" --job_name="smolvla-libero-$mode"
