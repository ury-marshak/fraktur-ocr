# Source from the project root before installing or running Kraken.
export TMPDIR="$PWD/tmp" UV_CACHE_DIR="$PWD/tmp/uv-cache" UV_PYTHON_DOWNLOADS=never
export XDG_CACHE_HOME="$PWD/tmp/cache" XDG_DATA_HOME="$PWD/tmp/data" XDG_CONFIG_HOME="$PWD/tmp/config"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HOME="$XDG_CACHE_HOME/huggingface"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HOME="$PWD/tmp/kraken-home"
mkdir -p "$HOME" "$XDG_CACHE_HOME" models tmp/kraken
source .venv/bin/activate
