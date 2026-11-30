#!/usr/bin/env bash
set -euo pipefail
for suite in libero_spatial libero_object; do
  bash python-env.sh camera_eval.py probe "$suite"
done
