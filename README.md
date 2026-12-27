# Fraktur OCR for Apple Silicon

Run two recognizers on the same detected lines and review their disagreements. The default pipeline uses Eynollah layout with the E3 fused FP32 Metal decoder, German Print MLX FP16, and Eynollah general MLX FP32 with Rust CTC. It keeps both readings rather than picking a winner.

This project focuses on OCR and, eventually, translation for 19th- and early 20th-century German Fraktur fashion and sewing magazines. Visual treatments here are provisional review aids. The sibling `../historical-pages/` project owns final visual enhancement. Keep OCR readings and geometry tied to the native scan, not to a particular rendering. See the [N1 line comparison](experiments/n1/README.md).

## Run

From the repository root, after setup:

```bash
(source kraken-env.sh && python3 dual_ocr.py examples/annoshow-plus.jpeg)
open tmp/dual/annoshow-plus/review.html
```

Pass multiple full-page scans with distinct filename stems to load the models once. Each run replaces `review.html`, `lines.json` and `alto.xml` under `<output>/<stem>/`. Use `-o` to change the output directory. See [workflow.md](workflow.md) for batch processing, backend options, conflict review and the JSON format.

Optional segmentation modes (use separate output directories for comparisons):

- `--segmentation simple` keeps full-page lines and adds nonduplicate detections from two 60%-wide vertical strips.
- `--segmentation quarters` prioritizes four overlapping 40%-wide vertical strips on sewing patterns and fills gaps from the full page. This can replace coarse full-page lines. The strips span 0–40%, 20–60%, 40–80% and 60–100% of the sheet. On four held-out pattern sheets this matched 251/302 sampled rows versus 245/302 for 35% strips (one-to-one box IoU ≥ 0.5, not recognition accuracy). Review bottom columns and numbered listings closely.

Both merge before recognition. Check decorative grids, vertical lettering and reading order in review; false positives remain. The default is unchanged (baseline).

## Resumable batch OCR

From the repository root, run a directory, PDF or mixed list of inputs:

```bash
(source kraken-env.sh && python3 -m fraktur_ocr.batch /path/to/issue /path/to/book.pdf -o tmp/collection)
```

The batch command uses automatic segmentation, processes each page independently and skips verified results on rerun. Unlike the single-page CLI, duplicate filenames in different directories are safe. See [batch processing and PDF coordinates](workflow.md#batch-processing) for routing, retries and output details.

Both CLIs export [versioned JSON](schemas/page-v1.schema.json) with both readings and [ALTO 4.4](https://www.loc.gov/standards/alto/) with one selected transcription per line. The export uses Eynollah by default; pass `--text-source german_print` for German Print instead. This selects a display reading, not a correction. Geometry is at line level, not word level.

## Provisional searchable PDF from an issue of JPEGs

Install the optional PDF writer in the project environment, then pass the same ordered JPEGs to both stages:

```bash
source kraken-env.sh
uv pip install reportlab==4.4.4
scans=(/path/to/issue/page*.jpg)
python3 -m fraktur_ocr.batch "${scans[@]}" -o tmp/issue/ocr
python3 issue_pdf.py --batch tmp/issue/ocr -o tmp/issue/searchable.pdf "${scans[@]}"
python3 issue_pdf.py --batch tmp/issue/ocr --diagnostic -o tmp/issue/diagnostic.pdf "${scans[@]}"
```

The last two commands read ALTO without running OCR. They embed the original JPEG streams and fit one text run per line. Supply images in reading order (use zero-padded filenames for shell globs). The writer checks source and XML hashes and raster dimensions. Page size uses a common 300 DPI unless overridden with `--dpi`. Use `--font /path/to/font.ttf` for a different embeddable Unicode font. Search text folds ſ to s and ⸗ to -; `--literal` retains the original ALTO spelling. The diagnostic shows the same text in translucent red. Search and selection geometry are approximate, especially in complex layouts.

## Project layout

| Path | Purpose |
| --- | --- |
| `dual_ocr.py` | CLI entry point |
| `fraktur_ocr/` | Page pipeline, enhancement, comparison and review HTML |
| `fraktur_ocr/layout/` | Tiling, networks, E3 decoder, regions, reading order and paired crops |
| `fraktur_ocr/recognition/` | German Print and Eynollah inference and input preparation |
| `native/ctc/`, `scripts/` | Rust decoder and its build script |
| `weights/` | One-time downloads and conversion to MLX SafeTensors |
| `tests/`, `examples/` | Regression tests and sample pages |
| `models/`, `tmp/` | Local weights, caches, native extension and results; not part of the runtime source |
| [archive/](archive/README.md) | Historical experiments, references and scans; not needed for OCR |

## First-time setup

Tested on Apple Silicon with Python 3.13, ImageMagick 7 (`magick`), `uv`, Rust/Cargo 1.87+ and Apple command-line tools. Run all commands at the repository root. `kraken-env.sh` activates `.venv` and redirects HOME and caches into the project, so use a subshell. Skip environment creation if `.venv` already exists.

```bash
UV_CACHE_DIR="$PWD/tmp/uv-cache" uv venv --python 3.13 .venv
(
  set -e
  source kraken-env.sh
  uv pip install kraken==7.3 mlx==0.33.0 opencv-python==5.1.0.95 scikit-image rapidfuzz pypdfium2==5.16.0
  bash scripts/build_ctc.sh
)
```

### Download and convert weights

Skip this section if the original German Print checkpoint and exported SafeTensors are already installed. The Zenodo OCR archive is large and includes other recognizers. Run the fetch and export modules with `python3 -m` so imports resolve from the repository root.

```bash
(
  set -e
  source kraken-env.sh
  curl -fL https://ub-backup.bib.uni-mannheim.de/~stweil/tesstrain/kraken/german_print/german_print_best.mlmodel \
    -o models/german_print_best.mlmodel
  python3 -m weights.export_german_print

  python3 -m weights.fetch_textline
  python3 -m weights.fetch_layout
  uv pip install --target tmp/layout-export onnx==1.24.0
  PYTHONPATH=tmp/layout-export python3 -m weights.export_layout

  curl -fsSL https://zenodo.org/api/records/21381102 -o tmp/line-search/zen.json
  python3 -m weights.fetch_ocr
  uv pip install --target tmp/expC/cnn/deps tensorflow==2.22.1
  python3 -m weights.export_eynollah
)
```

Keep `models/german_print_best.mlmodel` for Kraken and the four default exports: `german_print_fp16.safetensors`, `eynollah-general.safetensors`, `eynollah-main.safetensors` and `eynollah-textline.safetensors`. The default pipeline does not load TensorFlow or ONNX Runtime. Keep `tmp/port/eynollah_ctc.so` or rebuild it before use.

### Verify

The CPU layout reference and its parity test use ONNX Runtime and both source ONNX files. Some replay tests skip when local benchmark results are absent.

```bash
(
  set -e
  source kraken-env.sh
  uv pip install --target tmp/line-search/runtime --no-deps onnxruntime==1.32.0
  python3 -m unittest discover -s tests -v
)
```
