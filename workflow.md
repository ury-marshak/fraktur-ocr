# From a scanned page to an OCR review

The current workflow produces **two transcriptions per detected line and a list of disagreements**. It does not choose a winner, save human corrections, or train a model. Use the HTML for visual review and the JSON for downstream processing.

## 1. Run a page or an issue

Use the project root on Apple Silicon. For a fresh installation, follow the [README setup instructions](README.md) for German Print and the additional Eynollah dependencies and weights. No reference transcriptions or manual page regions are required.

```bash
# Try a page included in the repository.
(source kraken-env.sh && python3 dual_ocr.py annoshow-plus.jpeg)
open tmp/dual/annoshow-plus/review.html
```

For an issue, pass multiple pages in one invocation so the models load once. Replace the example input path with the scan directory:

```bash
(source kraken-env.sh && python3 dual_ocr.py -o tmp/dual/1912-07 /path/to/issue/page*.jpg)
```

Use full-page scans, not isolated line strips. The default output directory is `tmp/dual`. Each page gets a subdirectory named after its filename without the extension. For `page09.jpg`, the second command writes:

```text
tmp/dual/1912-07/page09/
├── review.html
└── lines.json
```

**Use a different output directory for each issue.** Duplicate stems in one invocation are rejected, and a later run with the same output path replaces the previous files. Keep review notes outside the generated files. The subshell confines the environment and cache settings to this run.

### Optional: accelerate Eynollah on Apple Silicon

MLX FP32 with Rust is the default. Use the same general checkpoint and vocabulary installed for TensorFlow. With Rust/Cargo 1.87+ and Apple’s command-line tools installed, build the PyO3 extension and export the weights once:

```bash
(
  set -e
  source kraken-env.sh
  bash build_ctc.sh
  python3 export_eynollah.py
)
```

Run `(source kraken-env.sh && python3 dual_ocr.py --eynollah mlx-fp32 -o tmp/dual-mlx annoshow-plus.jpeg)`. Use `--eynollah mlx` for FP16 or `--eynollah tensorflow` for the baseline. The MLX paths do not need TensorFlow at inference. The compiled library is local to this machine; rebuild it if `tmp/port` is cleared.

The MLX backends default to `--ctc-threads 8`. Each NumPy batch goes to Rust in one call; Rayon decodes independent lines and preserves their order. Use `--ctc-threads 1` for sequential decoding. `build_ctc.sh` keeps Cargo downloads, build output and the extension under `tmp/`. Rebuild after switching Python environments. TensorFlow uses its own decoder and does not accept these options.

MLX evaluates the identical grayscale branches once, folds convolution batch normalization into the weights, and uses a native width-10 CTC prefix beam on the CPU. The speedup includes all three changes. This is not a binary-image ensemble. Both backends use the same splitting, padding and resizing.

In the original M4 Pro comparison **with the C++ decoder**, one 205-line July 1912 page took 104.03 s with TensorFlow, 16.70 s with MLX FP32 and 16.95 s with MLX FP16 including startup. Eynollah alone took 53.476, 0.884 and 0.573 s respectively. FP32 reproduced every line; FP16 differed on one period in line 158. All three flagged the same 33 lines. These single-page results are not guarantees of parity on other scans.

For a warmed recognition-only comparison, run `python3 benchmark_eynollah.py --tensorflow` in the sourced environment. This requires the local Phase C paired crops, manifest and predictions. Timings include preprocessing and decoding, but exclude page layout, file reads and model loading. See `tmp/port/*.json` for the individual runs. `python3 -m unittest test_mlx_eynollah test_ocr_review` also checks the decoder and, when available, page results under `tmp/port/{tensorflow,mlx-fp32,mlx}/1912-07_page09/`.

With Rust built and the 64-piece benchmark results available, run `python3 benchmark_ctc.py`. It replays the same probability tensors for every thread configuration and checks exact text before timing full recognition. Results: `tmp/port/ctc-benchmark.json`. On the 190-line sample (210 pieces), the eight-thread Rust decoder reduced median FP16 decoding from 102.7 to 13.1 ms and total warmed Eynollah recognition from 573 to 467 ms. Those numbers exclude layout and startup.

### Experimental MLX segmentation

The `--layout` flag controls the two B3 segmentation networks independently of the recognizer. CPU layout is still the default. To convert the pinned ONNX models from the README once, use an isolated project-local package directory:

```bash
(
  set -e
  source kraken-env.sh
  uv pip install --target tmp/layout-export onnx==1.24.0
  PYTHONPATH=tmp/layout-export python3 export_layout_mlx.py
  python3 -m unittest test_layout_mlx
  python3 dual_ocr.py --layout mlx-fp32 -o tmp/layout-mlx annoshow-plus.jpeg
)
```

The exporter checks the SHA-256 of both ONNX files and writes separate SafeTensors under `models/`. No ONNX conversion is needed at runtime. Tiling, overlap blending, thresholds, region reconstruction and line cropping use the same code as the CPU reference. The optional `--layout mlx-fp16` is less faithful: on 12 local pages FP32 retained all 2,179 boxes and 2,178 byte-identical enhanced crops, while FP16 retained 2,162 boxes and 1,293 identical crops. Use FP32 when testing the port. With the original Experiment B artifacts available, reproduce the comparison using `python3 benchmark_layout_mlx.py mlx-fp32`.

## 2. How a page becomes paired readings

1. **Detect layout once.** Keep the original grayscale page. On a separate copy, normalize uneven illumination and adjust contrast. B3 combines Eynollah region and text-line masks, filters unsupported regions and joins compatible fragments within each region. It assigns a geometric reading order.
2. **Extract matching crops.** Mask neighboring lines and deskew each detected line. Determine the trim from the enhanced image and apply the same geometry to the original grayscale image. This pairs readings by construction, not by matching similar text afterward.
3. **Recognize each line twice.** The models use different pixel inputs but share the same page location and line ID.

| | German Print MLX | Eynollah general 20250930 |
|---|---|---|
| Input | Enhanced grayscale | Original grayscale, masked and deskewed |
| Sizing | Proportional Lanczos resize to 120 px high | White border on each side equal to 5% of crop height, rounded down; nearest-neighbor fit to 32 × 512 |
| Inference | FP16 MLX, width-sorted batches of 96, restored to page order | Single-pass MLX in batches of 64 with Rust CTC, or optional TensorFlow |

Eynollah may split a long line before padding. The enhanced crop must scale to at least 750 px wide at height 32, have more than 70 profile peaks, and offer a cut near the center. The two readings are joined with a space and compared as **one** line. This is separate from page segmentation.

## 3. What counts as a conflict

Both raw strings are retained. The comparator applies the same rules to copies of both strings, in this order:

| Rule | Example |
|---|---|
| Fold long s, double hyphen glyph and paired ASCII hyphens | `Floſſingarn` → `Flossingarn`, `Jagd⸗` → `Jagd-`, `7--11` → `7—11` |
| Trim and collapse whitespace | Tabs or repeated spaces become one internal space |
| Join a digit to a following ¼, ½ or ¾ | `2 ½` → `2½` |
| Remove spaces around an em dash between digits | `7 — 11` → `7—11` |

A line is a conflict if the resulting strings differ. `7 — 12` still conflicts with `7—11`, and `5 - 6` retains its ordinary hyphen and spaces. Normalization does not modernize spelling or consult a dictionary. If long s or original spacing matters, inspect the raw readings even on agreement lines.

## 4. Review the page

1. Open `review.html` locally. It embeds the line images and needs no server. When conflicts exist, the page initially shows only those lines.
2. Compare the highlighted text with the grayscale crop. **∅** marks a gap in one reading, not a printed character. Expand **Raw readings** to see what each model actually returned.
3. If the crop is clipped, ambiguous, or includes neighboring text, check the original scan. Distinguish a bad crop from a recognition error. Neither reading has to be correct.
4. Clear **Conflicts only** to inspect agreements. Compare the page against the full scan for missing captions, skipped lines and incorrect column order. Neither model can flag text omitted by their shared segmentation. A page with no detected lines needs manual inspection even though its conflict count is zero.
5. If recording corrections, keep the source page, run or commit, line ID, box, verified transcription and any uncertainty in a separate file. The HTML is read-only. Line IDs can change when segmentation changes.

### Worked example: July 1912, page 09, line 116

| Model | Normalized text |
|---|---|
| German Print | `Flossingarn im Stielstich konturierte, eine Jagd-` |
| Eynollah | `Flossingarn im Stielsich konturierte, eine Jagd-` |

Both models read `Floſſingarn` correctly. The disagreement is a missing `t` in Eynollah’s `Stielsich`. The scan also showed that the earlier reference `Flossgarn` was missing `in`. This is why a reference disagreement should be checked against the scan rather than resolved by voting.

## 5. Use the JSON

`lines.json` contains the absolute source path (`source`), all detected `lines` in estimated reading order, and `conflict_ids`. Each line has:

- `id`: zero-based within this page; `region`: the detected region number.
- `box`: approximate page coordinates `[left, top, right, bottom]` in pixels. A rectangular crop alone will not reproduce masking and deskew.
- `raw` and `normalized`: each keyed by `german_print` and `eynollah`.
- `conflict`: whether normalized readings differ; `edits`: paired character spans in those **normalized** strings, not raw text or pixel coordinates.

Spans are zero-based and end-exclusive. For line 116, `[21, 22]` selects the `t` in German Print and `[21, 21]` marks its absence in Eynollah. Do not apply these offsets directly to the raw readings.

List conflicts from the included example using only Python’s standard library:

```bash
python3 - <<'PY'
import json
from pathlib import Path
page = json.loads(Path('tmp/dual/annoshow-plus/lines.json').read_text())
for line in page['lines']:
    if line['conflict']:
        pair = line['normalized']
        print(line['id'], pair['german_print'], pair['eynollah'], sep='\t')
PY
```

## 6. Verify the baseline

```bash
(source kraken-env.sh && python3 -m unittest -v test_ocr_review)
```

The tests check normalization, real differences, gap highlighting and HTML escaping. The replay test runs only when `tmp/phaseC/lines.tsv` is available. It checks saved predictions, not fresh inference.

At pipeline commit `7f4947c`, the corrected 190-line sample had **35 conflict lines**. Against 8,940 normalized reference characters, German Print had 38 edits and Eynollah had 34. The separate end-to-end July 1912 page run produced **205 lines and 33 conflicts**. Conflict counts measure review workload, not error rates: one line can contain several errors, and both models can make the same error.

Implementation: [page runner](dual_ocr.py) · [region detection and ordering](b3_regions.py) · [paired crop extraction](benchmark_layout.py) · [comparison and HTML](ocr_review.py) · [regression tests](test_ocr_review.py).
