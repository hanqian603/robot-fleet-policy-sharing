#!/bin/bash
set -eu
cd "$(dirname "$0")"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/workspace/MergeVLA:/workspace/LIBERO:/workspace/outputs/cross-station-generalization-20261201
for k in 1 2 4 8 16 32; do
  echo "K=$k $(date -Is)"
  /workspace/venvs/mergevla/bin/python -u rerun_private.py "$k" >"k$k.log" 2>&1 || { tail -n 18 "k$k.log"; exit 1; }
  grep '^SCALING_JSON:' "k$k.log"
  if grep -q '"status": "oom"' "k$k.log"; then break; fi
done
echo "DONE $(date -Is)"

