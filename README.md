# Fraktur OCR experiments

## Dual OCR and conflict review (Apple Silicon)

See [the OCR workflow](workflow.md) for batch processing, normalization rules, conflict review and the JSON format.

Run from the project root after the German Print setup below and the additional setup here. No benchmark data, manual zones or references are needed. With an existing installation:

```bash
(source kraken-env.sh && python3 dual_ocr.py -o tmp/dual annoshow-plus.jpeg)
```

Pass multiple page paths with distinct stems to reuse the models. Each run replaces `lines.json` and `review.html` under `<output>/<stem>/`. The self-contained HTML shows masked, deskewed grayscale crops and highlights differences; uncheck **Conflicts only** to inspect agreements. JSON contains every line, zero-based IDs, region, approximate page box `[left, top, right, bottom]` in pixels, raw and normalized readings, half-open character spans in each normalized string and a `conflict_ids` index. Empty spans denote gaps. No automatic winner is chosen. Agreement does not guarantee correctness or detect missed lines. Reading order is geometric and should be checked on complex layouts.

1. Enhance the full page and run B3 using the fused FP32 Metal decoder (E3) by default (Eynollah early regions plus text lines, fragment joining and deskew). Apply the same mask, transform and trim to the original grayscale page.
2. German Print uses enhanced crops, proportional Lanczos at height 120 and FP16 MLX, width-sorted batches of 96. Eynollah general 20250930 uses original gray, standard long-line splitting based on the enhanced crop, 5% white padding per side and nearest-neighbor fitting to 32 × 512. MLX runs a single grayscale pass and Rust decodes it. The optional TensorFlow baseline receives identical grayscale RGB tensors on both inputs.
3. Compare after folding ſ to s, ⸗ to -, -- to —, collapsing whitespace, joining digits to ¼, ½ or ¾ and removing spaces around an em dash **only between digits**. Preserve the raw readings separately.

Additional setup for a fresh installation (after `python3 export_mlx.py` below):

```bash
source kraken-env.sh
uv pip install opencv-python==5.1.0.95 rapidfuzz scikit-image
uv pip install --target tmp/line-search/runtime --no-deps onnxruntime==1.32.0
uv pip install --target tmp/expC/cnn/deps tensorflow==2.22.1
python3 fetch_textline.py
python3 fetch_layout.py  # also retrieves the full layout model for experiments
curl -fsSL https://zenodo.org/api/records/21381102 -o tmp/line-search/zen.json
python3 fetch_ocr.py  # large archive; also contains other recognizers
# MLX FP32 + Rust is the default. Requires Cargo/Rust 1.87+ and Apple command-line tools.
bash build_ctc.sh
python3 export_eynollah.py
uv pip install --target tmp/layout-export onnx==1.24.0
PYTHONPATH=tmp/layout-export python3 export_layout_mlx.py
python3 -m unittest test_mlx_eynollah test_ocr_review
```

Models, runtime packages, outputs and scans under `tmp/` are local, not distributed in the commit. The optional replay test uses `tmp/phaseC/lines.tsv` with the corrected 1912 reference: 35 disagreements out of 190 lines, 38 German Print and 34 Eynollah character edits over 8,940 reference characters. These are sample results, not full-page accuracy.

## Earlier experiments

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
