#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=/workspace/MergeVLA/fusion_bench:/workspace/MergeVLA:/workspace/LIBERO
exec /workspace/venvs/mergevla/bin/python -u "$@"
