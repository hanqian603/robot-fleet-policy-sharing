#!/usr/bin/env bash
set -euo pipefail
mkdir checkpoint-links
for source in /workspace/checkpoints/MergeVLA-LIBERO/{Spatial,Object} \
  /workspace/pretrained_models/Pretrained-VLM \
  /workspace/outputs/merged/merged_4_libero_TATallMask_VLM_weighted_average_AQ_PP_AH_MoE_ALL_AHnum_1_k_8; do
    dest="checkpoint-links/$(basename "$source")"
    mkdir "$dest"
    for file in "$source"/*; do
      name=$(basename "$file")
      case "$name" in
        config.json|configuration_prismatic.py|modeling_prismatic.py) cp "$file" "$dest/" ;;
        *.back.*) ;;
        *) ln -s "$file" "$dest/$name" ;;
      esac
    done
done
