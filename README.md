# Fraktur OCR experiments

Compare Kraken's German Print recognizer with an MLX port on the two included `annoshow-plus` scans. `kraken_pages.py` defines the text regions for those scans, not a general page detector.

## MLX benchmark on Apple Silicon

Tested with Python 3.13, Kraken 7.3, MLX 0.33.0 and ImageMagick 7 (`magick`). From the repository root, with `uv` and Python 3.13 installed:

```bash
# Only if .venv does not already exist:
uv venv --python 3.13 .venv

# Use a subshell because kraken-env.sh redirects HOME and caches locally.
(
  source kraken-env.sh
  uv pip install --python .venv/bin/python3 kraken==7.3 mlx==0.33.0
  curl -fL https://ub-backup.bib.uni-mannheim.de/~stweil/tesstrain/kraken/german_print/german_print_best.mlmodel \
    -o models/german_print_best.mlmodel
  python3 export_mlx.py
  python3 benchmark_mlx.py --batch 96 --fp16
  python3 sweep_mlx.py --compile --batches 96 128
  python3 profile_mlx.py
)
```

- `export_mlx.py` converts and verifies the FP32 and FP16 SafeTensors files, including vocabulary metadata. The original checkpoint is still needed for Kraken's preprocessing, geometry and reference inference.
- `benchmark_mlx.py` checks FP32 logits on sample lines and compares transcriptions with PyTorch MPS. `sweep_mlx.py` reloads the exported files and uses a fixed MPS batch-96 reference. Omit `--compile` to run the sweep without runtime Metal compilation.
- `profile_mlx.py` uses compiled FP16 at batch 96. It compares Kraken and native greedy decoding, checking text, character positions and confidences. Stage timings synchronize GPU work separately from the alternating end-to-end trials.

Results go to `tmp/kraken/mlx/`. Recognition timings exclude page preparation and model loading. `kraken-reference.tsv` covers only 40 lines (one-based page and zero-based line index); sample error rates are not full-page accuracy measurements. The downloaded and exported weights, generated results, local environment and caches are not tracked.
