# Phase K — where can we replace printed text?

From the repository root, with the February 1913 batch available:

```bash
(
  source kraken-env.sh
  python3 -m experiments.geometry.capture
  python3 -m experiments.geometry.report
)
open tmp/phase-k/index.html
```

The viewer works offline; keep the page folders alongside it. Click a line or select a region, then Frame. Drag and scroll, press 1–4 to compare shapes, A for raw/levels, and hold Space to hide overlays. The first three mask layers support an independent full-page/strip selector. Simulate removal paints flat ivory, not reconstructed paper. Nothing edits the source scans, OCR batch or PDF.

Capture expects a single issue with distinct `pageNN.jpg` stems and single-frame JPEG inputs. Use `--batch`, `--pages 03,09` and a fresh `--out` for another sample. Pass the same `--out` to report; it includes **all** completed traces there. `--refresh` rebuilds geometry and previews from saved traces without inference. Use a fresh directory for new captures to avoid mixing runs.

## Data flow

- `capture.py` replays fused MLX layout and the existing crop and merge routines. The two opaque crop payloads in merge are replaced by provenance and a placeholder. Recognition is not repeated. The scan digest must match the batch manifest; final line count, sequence of region IDs and every box must match the cached readings before writing `trace.json`.
- Per view, `viewN.npz` stores main and line masks, B3 labels and connected component IDs at prediction scale. View 0 is full page. For each retained line the trace includes the view, local region and component IDs. Map mask edges to page pixels using the view's horizontal offset plus its width divided by mask width, and page height divided by mask height on the vertical axis.
- `report.py` independently maps the 0.2nd and 99th luminance percentiles of the original to 0 and 255, applying one linear levels curve to all channels. Ranges under 32 levels stay unchanged. No OCR enhancement enters the levels preview; no preview enters inference. Source JPEGs are copied verbatim. Levels previews are re-encoded for display.
- `geometry.json` stores native page pixel paths, per-region line references, metrics and provenance. K1 is the enclosing rectangle. K2 is the union of line boxes. K3 is the entire owning B3 region in its source view, even when some lines were rejected during recovery. K4 intersects K3 with both the retained connected components and the retained line boxes, each dilated by 18% of median line height (minimum 2 px). This is a candidate removal mask, not a typesetting polygon or a text classifier. K3/K4 use even-odd rings, with 1 px simplification for display; K2 uses nonzero winding. Metrics use raster masks before polygon simplification. Keep the NPZ arrays for exact prediction data.

## February 1913 pilot

11 pages (01, 02, 03, 09, 10, 13, 17, 19, 20, 21, 23), 413 regions and 2,221 retained lines. All matched cached geometry. Each hit counts another region's line center inside a candidate mask, summed over regions. Counts are not unique lines. Dark pixels are luminance <102 after display levels, before JPEG encoding. Inside/outside refers to the region's own K2 line boxes. Neither metric measures actual text recall or artwork loss.

| Shape | Other centers | Regions with hits | Dark inside | Dark outside |
|---|---:|---:|---:|---:|
| K1 | 256 | 33 | 6,055,668 | 3,196,914 |
| K2 | 1 | 1 | 6,055,668 | 0 |
| K3 | 467 | 31 | 4,973,228 | 1,166,686 |
| K4 | 0 | 0 | 4,899,791 | 15,229 |

Review anchors:

- **09 R12**: K1 covers 23 other line centers. K4 follows the garment and includes all 34,367 dark pixels in the region's boxes. Compare K1 and K4 with removal enabled.
- **19 and 20**: 306 of 467 K3 hits. A retained full-page fallback line can bring back a large block already represented by finer strip lines. Keep the original masks but never apply them indiscriminately after merging.
- **10 R1**: very wide boxes cross an illustration between text fragments. Page 10 accounts for 843,444 of the 1,155,877 dark pixels inside K2 but outside K4. That difference is not all missed text. Investigate splitting distant fragments before recognition.
- **21**: embroidery is lost even with K4 and no foreign-center hits. Test artwork rejection before permitting visual replacement. **03** is a useful contrast for ordinary body text wrapping around a figure.

Next: evaluate text eligibility independently of mask geometry. Annotate samples of true printing and protected artwork before choosing a production mask; use separate criteria for search and visual removal.
