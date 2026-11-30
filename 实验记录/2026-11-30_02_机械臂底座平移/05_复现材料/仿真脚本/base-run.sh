#!/usr/bin/env bash
set -euo pipefail
for suite in libero_spatial libero_object; do
  printf '\n%s %s %s\n' "$(date -Is)" "$1" "$suite"
  bash python-env.sh base_eval.py "$1" "$suite" --trials 10
done
