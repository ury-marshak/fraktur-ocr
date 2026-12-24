# Experiment G: segmentation diagnostics on Der Bazar

This is an offline experiment, not a change to the CLI. Start with [the local contact sheet](../../tmp/segG/index.html) after generating the report. The HTML uses relative paths to the 20 original test JPEGs; `regions.pdf` and `contact.jpg` are portable. `proposals.html` embeds the proposed crops. For a page, switch layers or select a pair and click boxes to inspect recognition. Hiding the overlay reveals the original, not an enhanced rendering.

## Reproduce

Requires the local 20-page sample `tmp/test-samples/bazar/*.jpg` and matching frozen `tmp/bazar/<stem>/lines.json` (including `landscape_split`), the default local MLX weights, ImageMagick and the built CTC extension. Run from the repository root. The experiment never opens the PDF volumes. It writes only to `tmp/segG/`. For a new dataset or different model/thresholds, use a fresh output directory: cache and view replay are keyed by scan stem, not content.

```bash
(
  set -e
  source kraken-env.sh
  export PYTHONPATH=.
  python3 experiments/segmentation/infer.py
  python3 experiments/segmentation/diagnostics.py
  python3 experiments/segmentation/sheets.py
  python3 experiments/segmentation/report.py
  python3 experiments/segmentation/verify.py
)
```

`infer.py --cache-only` produces the numerical G0 inputs without G5. The cache is disposable after diagnostics and the sweep. `report.py` reruns the geometric matching and does not need the cache. The JSON diagnostics, comparison tables and PDF/HTML outputs do not require the raw probability arrays. Per-view `seconds` measure incremental work with reused masks (and exclude OCR); do not compare them as standalone inference benchmarks.

## What was measured

- **G0** runs E3 at the deployed scales, reproducing the two independent halves for the pattern sheet and spread. `diagnostics.py` inspects production function locals at return to audit membership, rejected components, region labels and crop transforms. It checks boxes and region IDs against frozen outputs. Contours are the outer accepted-region boundaries, not line coverage. `diag/<stem>.json` stores full-page pixel boxes, outlines, causes and counts.
- **G1** uses adaptive dark ink thresholding at source resolution, subtracting the union of actual masks after undoing deskew and trim by nearest-neighbor mapping. This is a pixel-center coverage approximation, not the bicubic sampler's full footprint. White pixels in the reduced residual preview include artwork, rules, borders and noise. It is not a missing-text percentage. Light lettering on dark paper needs special attention.
- **G2** groups glyph-like residual components using a local scale estimated from detected lines. **G3** checks 1.65–5.4 times the nearby pitch in the same region for residual ink. **G4** checks rejected components, boundary suppression and high non-winning text scores. `prob` and `regionprob` are mean 0–255 scores. Candidates share residual size, density and ink filters. Methods overlap. Small isolated labels and partial losses can evade them.
- **G5** widths (main/line): A 1200/2000, B 1200/2400, C 1200/2800, D 1600/2400, E 1600/3200, F 1000/1600. Threshold each line model at its inference size and map masks to B3's 2000 px working width before component filtering. `shift` keeps the outer boundary tiles, replacing interior origins with adjacent grid midpoints; the tile count also changes. For undersized inputs, white-pad as needed to the minimum model tile then trim predictions. A is a single whole page even on the two landscape scans: keep it distinct from the deployed half-page baseline.
- **G5a** independently segments TL/TR/BL/BR 70% × 70% views at A's input widths using the same page enhancement. Intervals on each axis are [0,70%] and [30%,100%]. Each view gets its own line crops and both recognizers. `views/` stores full-page `[left,top,right,bottom,region]` and raw GP/Eynollah texts for these views and A. The 18 portrait A readings reuse frozen OCR only after exact ordered box equality. Changes reflect both magnification and context; this is not an isolated test of one variable.
- **Comparison**: `pairs.tsv` and `comparisons/` cover six alternate full-page runs vs A, four windows vs A, all six window pairs, plus five comparisons against the frozen halves on each landscape scan. Exclude boxes crossing or within 0.5% of a page dimension of an internal shared edge; exclude their likely fragments (intersection ≥50% of the smaller area). Only intersecting exclusions count. Match one-to-one by maximum cardinality at box IoU ≥0.50, then maximum summed IoU. OCR never affects geometry matching. GP/EY equality uses existing normalization on matched pairs. The same line may appear in multiple pairs. This measures consistency, not recall or CER.
- **Review proposals**: compare every view against the original frozen boxes, not just A. Require interior boxes with summed intersection under 20% of candidate area, then greedily cluster widest first at IoU ≥0.50. Each view gets at most one vote. Mark support from G2–G4 at intersection ≥50% of smaller box. These conservative tests miss clipped extensions, may split a physical line into multiple proposals and can include art. The gallery shows the representative box, not necessarily the exact crop for each reading. Nothing is fed back into production.

`verify.py` includes synthetic seam, duplicate and empty-case checks and validates all 20 replays. `summary.json` includes the portrait-only sensitivity analysis; `pages.tsv` uses frozen counts for `lines`, not single-view counts. All coordinates refer to the extracted JPEG, not PDF points.
