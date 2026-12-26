#!/bin/bash
set -eu
export P=${HISTORICAL_PAGES:-$HOME/work/historical-pages}
export PYTHONPATH="$PWD:$P/.venv/lib/python3.12/site-packages" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
py=$HOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3
mkdir -p tmp/multiview
for task in "$@"; do
  if [[ $task == score ]]; then
    "$py" -Bsu experiments/multiview/score.py
  else
    "$py" -Bsu experiments/multiview/screen.py "$task"
  fi
done
