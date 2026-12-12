#!/bin/bash
set -eu
while [ ! -f logs/merge.exit ]; do sleep 3; done
test "$(cat logs/merge.exit)" = 0
exec bash env.sh sim16.py
