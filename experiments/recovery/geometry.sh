set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export P=${HISTORICAL_PAGES:-$HOME/work/historical-pages}
export HF_HUB_OFFLINE=1
PYTHONPATH="$PWD:$P/.venv/lib/python3.12/site-packages" "$HOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3" -Bs - <<"PY"
from experiments.multiview import screen
screen.PAGES=("13","17")
screen.run("heron")
PY
tmp/bonn_layout/env/bin/python -B - <<"PY"
from experiments.bonn_layout import run
for name,model in (("base",run.baseline_model()),("layout",run.layout_model())):
    for n in ("13","17","20"):
        target=run.OUT/f"{n}-{name}.png"
        if not target.exists():
            with run.Image.open(f"tmp/phase-m/page{n}/scan.jpg") as im:
                run.infer(im.convert("L"),model,name=="layout").save(target)
            print(target,flush=True)
PY
