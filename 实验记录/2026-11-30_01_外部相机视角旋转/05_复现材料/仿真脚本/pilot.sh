#!/usr/bin/env bash
set -euo pipefail
for suite in libero_spatial libero_object; do
  for policy in expert merged; do
    printf '\n%s %s %s\n' "$(date -Is)" "$suite" "$policy"
    bash python-env.sh camera_eval.py "$policy" "$suite" --trials 10 --yaw 25
  done
done
