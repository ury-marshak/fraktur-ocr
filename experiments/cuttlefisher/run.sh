#!/usr/bin/env bash
set -eu
d=$PWD/tmp/cuttlefisher
mkdir -p "$d"
export PYTHONPATH=$d/orig YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=$d/config MPLCONFIGDIR=$d/mpl XDG_CACHE_HOME=$d/cache TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
.venv/bin/python -Bs -m experiments.cuttlefisher."${1:-infer}"
