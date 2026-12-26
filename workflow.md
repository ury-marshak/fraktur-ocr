# From a scanned page to an OCR review

The current workflow produces **two transcriptions per detected line and a list of disagreements**. It selects a configurable reading for export but does not adjudicate disagreements, save human corrections, or train a model. Use the HTML for visual review and the JSON for downstream processing.

## 1. Run a page or an issue

Use the project root on Apple Silicon. For a fresh installation, follow the [README setup instructions](README.md) for German Print and the additional Eynollah dependencies and weights. No reference transcriptions or manual page regions are required.

```bash
# Try a page included in the repository.
(source kraken-env.sh && python3 dual_ocr.py examples/annoshow-plus.jpeg)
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
├── alto.xml
└── lines.json
```

**Use a different output directory for each issue.** Duplicate stems in one invocation are rejected, and a later run with the same output path replaces the previous files. Keep review notes outside the generated files. The subshell confines the environment and cache settings to this run.

## Batch processing

```bash
source kraken-env.sh
python3 -m fraktur_ocr.batch /path/to/issues /path/to/volume.pdf -o tmp/collection
```

Directories are scanned recursively in lexical order for JPEG, PNG, TIFF and PDF. Hidden directory entries and the output tree are skipped. PDFium renders one page at a time (`--dpi 300` by default); multipage TIFFs are extracted one frame at a time. Images use stored raster orientation. Inputs remain unchanged. Models load once, on the first uncached page. Use only one writer per output directory.

- Batch `--segmentation auto` uses `quarters` for landscape images at least 8,000 pixels wide (for PDFs, width at 300 DPI), otherwise `simple`. This is a heuristic for these collections, not general layout classification. Low-resolution patterns and large double-page spreads may need an explicit override: `--segmentation quarters`, `simple` or `baseline`. Legacy `dual_ocr.py` still defaults to baseline.
- Each page lives in `pages/<stem>-<path-hash>/<one-based-page-number>/`. The same absolute source path maps to the same directory when retried. The index is the physical PDF page or TIFF frame, not the printed page number. A single image is page 1. Moving a source creates a new identity.
- `manifest.jsonl` logs one event per attempted or skipped page (including failures, timing, run ID and relative output directory). Use the latest event for a source/page, not a count of all events. `configs/<config_id>.json` records options, package versions, application code digest and model/decoder hashes. Exit status is 1 if any pages failed, 2 if no pages were found. Check failures before using an older output folder.
- Rerun the same command to resume. Only pages with a matching `complete.json` receipt and intact output hashes are skipped. The receipt is written last. Input content, configuration, code or model changes invalidate results; changing a PDF invalidates all its pages. Use `--force` after external changes such as an ImageMagick upgrade. Keep corrections outside generated folders. `--no-review` omits the embedded-image HTML to save space.

### ALTO and future PDF text layers

Each page has a UTF-8 `alto.xml` in the [Library of Congress ALTO 4.4 format](https://www.loc.gov/standards/alto/v4/alto-4-4.xsd). `TextLine` carries HPOS, VPOS, WIDTH and HEIGHT in pixels. One `String` holds the whole line in CONTENT. There are no fabricated token coordinates or calibrated scores. Block runs follow estimated reading order. Blank pages have an empty PrintSpace.

Both CLIs select raw Eynollah for `text` and ALTO by default. `--text-source german_print` changes the exported reading without discarding either model. ALTO replaces XML-invalid characters with U+FFFD. Both outputs include the absolute input path; redact it before publication if necessary.

For an unrotated PDF with a zero-origin page of W × H points and a rendered raster w × h pixels, a JSON box [l,t,r,b] corresponds to the PDF rectangle [l·W/w, (h−b)·H/h, r·W/w, (h−t)·H/h]. Use the actual rendered dimensions rather than nominal DPI because of rounding. For rotated pages or nonzero crop origins, use the inverse renderer transform. This is a line rectangle, not a typographic baseline. The batch command never rewrites a PDF. For JPEG issues see the separate [provisional PDF writer](README.md#provisional-searchable-pdf-from-an-issue-of-jpegs). Exact word highlighting requires word alignment beyond these line detections.

### Default models and alternatives

Both layout networks use **E3** (`--layout mlx-fused`). One Metal kernel resizes features and appends skip channels before each convolution. It preserves the FP32 interpolation order of the unfused `--layout mlx-fp32` path. On 12 pages, median mask generation fell from 2.382 s to 1.808 s, with identical masks and all 2,179 paired crops unchanged. This measures layout masks, not total OCR time.

- If Metal JIT is unavailable for the fused kernel, try `--layout mlx-fp32`. The ONNX reference, `--layout cpu`, changes segmentation only; German Print still requires MLX.
- `--layout mlx-split` (E5) splits the last convolution. It matched the sample crops but changes floating-point summation order. `--layout mlx-fp16` changed many crops and is not recommended for parity checks.
- Both MLX recognizers use width-10 Rust CTC prefix search with eight workers each. Eynollah defaults to `--eynollah mlx-fp32`. Use `--ctc-threads 1` for serial decoding. Rebuild with `bash scripts/build_ctc.sh` after changing Python environments or clearing `tmp/port`.
- `--eynollah mlx` selects FP16, which changed one period on the July 1912 page. `--eynollah tensorflow` uses the reference model and its own decoder; `--ctc-threads` then affects only German Print. TensorFlow is not loaded by default.

See [setup and conversion](README.md) for prerequisites and [historical measurements](archive/README.md) for benchmark details.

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

### Inspect uncertain agreements

Clear **Conflicts only**, then sort by closest runner-up or highest mean/peak entropy. Sorting uses the larger of the two models’ values per line. Expand the summary below either reading for the raw alternative texts. A close alternative can expose a shared mistake; a large margin does not prove correctness.

## 5. Use the JSON

The internal [page schema v1](schemas/page-v1.schema.json) records `schema_version`, `width`, `height`, `page_number`, selected segmentation, `text_source` and timing. Batch pages also record the original file SHA-256, the configuration ID and PDF render DPI (null for images).

`lines.json` contains the absolute source path (`source`), all detected `lines` in estimated reading order, and `conflict_ids`. Each line has:

- `id`: zero-based within this page; `region`: the detected region number.
- `box`: approximate page coordinates `[left, top, right, bottom]` in pixels from the top-left; right and bottom are exclusive. A rectangular crop alone will not reproduce masking and deskew.
- `text`: the selected raw reading, also emitted in ALTO.
- `raw` and `normalized`: each keyed by `german_print` and `eynollah`.
- `conflict`: whether normalized readings differ; `edits`: paired character spans in those **normalized** strings, not raw text or pixel coordinates.
- `ctc`: per-model diagnostics keyed like `raw`. The TensorFlow reference returns null for Eynollah only. Rebuild the Rust extension after upgrading from a text-only decoder.

Each diagnostic includes `frames`, `mean_entropy_bits` and `max_entropy_bits`. Entropy is −Σ p log₂ p over the original softmax classes (including blank) at each valid frame. Batch padding is excluded. This is not transcript entropy; confident blanks dilute the mean, and models differ in frame count and vocabulary.

`runner_up_ratio` is the second distinct raw reading's score divided by the best (null if absent). `alternatives` contains up to five distinct raw texts, each with `score_ratio` and `log_gap` = −ln(ratio). A tie has ratio 1 and gap 0. These are relative prefix masses after width-10 pruning and 1e-7 smoothing, not calibrated probabilities. For duplicate rendered texts keep the strongest prefix. Split Eynollah lines combine piece scores by multiplication, frame-weight the mean entropy and take the larger peak. Normalization happens only for conflict comparison.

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
(source kraken-env.sh && python3 -m unittest discover -s tests -v)
```

The tests check layout, decoding, normalization, real differences, gap highlighting and HTML escaping. The replay test runs only when `tmp/phaseC/lines.tsv` is available. It checks saved predictions, not fresh inference.

At pipeline commit `7f4947c`, the corrected 190-line sample had **35 conflict lines**. Against 8,940 normalized reference characters, German Print had 38 edits and Eynollah had 34. The separate end-to-end July 1912 page run produced **205 lines and 33 conflicts**. Conflict counts measure review workload, not error rates: one line can contain several errors, and both models can make the same error.

Implementation: [page runner](fraktur_ocr/pipeline.py) · [region detection and ordering](fraktur_ocr/layout/regions.py) · [paired crop extraction](fraktur_ocr/layout/crops.py) · [comparison and HTML](fraktur_ocr/review.py) · [regression tests](tests/test_ocr_review.py).
