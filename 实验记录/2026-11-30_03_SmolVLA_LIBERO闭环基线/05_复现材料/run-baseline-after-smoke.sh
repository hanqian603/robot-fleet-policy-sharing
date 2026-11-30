#!/usr/bin/env bash
set -euo pipefail
for i in $(seq 1 200); do
  test ! -f smoke.exit || break
  sleep 3
done
test "$(cat smoke.exit)" = 0
test -s smoke/eval_info.json
exec bash run-eval.sh baseline
