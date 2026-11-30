#!/usr/bin/env bash
set -euo pipefail
p=/data/user2/smolvla-fresh-20261104
export UV_CACHE_DIR="$p/cache/uv"
uv=/home/user2/flaciber/TZB/.uv/uv
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
"$uv" pip install --dry-run --python "$p/.venv/bin/python" 'hf-libero==0.1.5' 'mujoco==3.2.7' scipy 2>&1 | tee resolve-overlay.log
sed -nE 's/^ \+ ([^ ]+).*/\1/p' resolve-overlay.log > sim-overlay-requirements.txt
grep -qx 'mujoco==3.2.7' sim-overlay-requirements.txt
if grep -Eq '^(torch|transformers|numpy|lerobot)==' sim-overlay-requirements.txt; then
  echo "unexpected base dependency upgrade"
  exit 1
fi
"$uv" pip install --python "$p/.venv/bin/python" --target "$PWD/sim-overlay" --no-deps -r sim-overlay-requirements.txt
PYTHONPATH="$PWD/sim-overlay" "$p/.venv/bin/python" -c 'import importlib.metadata as m; print({p:m.version(p) for p in ("hf-libero","mujoco","robosuite","numpy","torch","lerobot")})'
