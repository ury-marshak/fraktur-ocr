#!/bin/bash
# Run from the project root. Install and download are independent.
set -eu
mkdir -p tmp/orli
cd tmp/orli
export UV_CACHE_DIR=$PWD/cache UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1
case ${1:-} in
  install)
    test -x env/bin/python || uv venv --python 3.12 env
    test -d src/.git || git clone https://github.com/mittagessen/orli.git src
    git -C src checkout --detach f495aeede391640aedab9ab552ac0099d6e25a6c
    uv pip install --python env/bin/python ./src kraken==7.0.3
    uv pip freeze --python env/bin/python > packages.txt
    ;;
  model)
    verify() { test "$(md5 -q "$1")" = a9a6b0caf497203e758dbd4fc624af10; }
    if test -f orli_base.safetensors; then verify orli_base.safetensors; exit; fi
    if ! test -f model.part || test "$(stat -f %z model.part)" -lt 594442756; then
      curl -fsSL -C - --retry 3 --speed-limit 1024 --speed-time 180 \
        -w 'received %{size_download} bytes at %{speed_download} B/s\n' \
        'https://zenodo.org/records/20558179/files/orli_base.safetensors?download=1' -o model.part
    fi
    verify model.part || { echo 'Bad MD5. Move model.part aside before retrying.' >&2; exit 1; }
    mv model.part orli_base.safetensors
    ;;
  *) echo 'Use setup.sh install or setup.sh model' >&2; exit 2;;
esac
