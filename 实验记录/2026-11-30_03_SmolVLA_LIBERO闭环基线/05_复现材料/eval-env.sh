#!/usr/bin/env bash
root=/data/user2/smolvla-fresh-20261104
run="$root/outputs/smolvla-libero-20261130-160604"
export PYTHONPATH="$run/sim-overlay"
export HF_HOME="$run/hf-cache"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH="$run/libero-config"
export http_proxy=http://127.0.0.1:17898 https_proxy=http://127.0.0.1:17898
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
unset all_proxy ALL_PROXY
python="$root/.venv/bin/python"
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1
