#!/bin/bash
set -eu
cd "$(dirname "$0")"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/workspace/MergeVLA:/workspace/LIBERO:/workspace/outputs/cross-station-generalization-20261201:/workspace/outputs/exp14-viewpoint-20261209/scripts
exec /workspace/venvs/mergevla/bin/python -u "$@"
