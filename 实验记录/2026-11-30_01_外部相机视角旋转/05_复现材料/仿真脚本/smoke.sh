#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=/workspace/MergeVLA/fusion_bench:/workspace/MergeVLA:/workspace/LIBERO
out=$PWD
merged=/workspace/outputs/merged/merged_4_libero_TATallMask_VLM_weighted_average_AQ_PP_AH_MoE_ALL_AHnum_1_k_8
/workspace/venvs/mergevla/bin/python -u /workspace/MergeVLA/experiments/robot/libero/run_libero_eval.py \
  --model_family mergevla --pretrained_checkpoint "$merged" \
  --pretrained_vlm_checkpoint /workspace/pretrained_models/Pretrained-VLM \
  --task_suite_name libero_spatial --num_images_in_input 2 \
  --load_moe True --k_gate 8 --action_head_layer_num 1 \
  --num_trials_per_task 1 --use_wandb False --seed 7 \
  --local_log_dir "$out/smoke-eval" --run_id_note camera_baseline_smoke
