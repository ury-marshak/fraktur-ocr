# M3.5 · Supersampled ink as grayscale guidance

**Finding:** retain the current OCR paths. Test paper normalization or plain page levels as extra readings for disputed digits on independent scans. Strong ink guidance is not a general improvement, particularly for Bonn September. No production changes.

Open `tmp/ink/index.html` locally. Pan both images with two fingers or drag, pinch to zoom, compare A3 vs A7, or choose the high-resolution mask and the coverage image. The native threshold is a 51px approximation for A10/A11, not the four high-resolution thresholds. The difference preview is 128 + A7 − A3. Details are native page windows before deskew; OCR scores are for the fixed line inside the window. In challenge mode color tests digit sequences only. The B0 line-only control is in the table, not a full-page treatment. 4× is available on the 35 sampled reference lines only. Layout view uses boxes, not text. The tables are also available as `tmp/ink/refs.tsv`, `tmp/ink/stress.tsv`, `tmp/ink/layout.tsv`.

## Reproduce

Use the original Phase C line manifest, reference, matching full-page grayscale maps and enhanced pages, Phase L/M pilot artifacts, Bonn models from `experiments/flow/M4_RESEARCH.md`, and the sibling Historical Pages project with built native Rust backend (default `../historical-pages`, override `HISTORICAL_PAGES`). Run serially from root to limit GPU memory. Start with a new `tmp/ink/` after moving any previous results elsewhere: inference skips existing JSON for resumption, not content validation.

```bash
(
 set -e
 source kraken-env.sh
 python3 -m experiments.ink.freeze
 python3 -m experiments.ink.stress
 python3 -m experiments.ink.recognize refs
 python3 -m experiments.ink.recognize stress
 python3 -m experiments.ink.layout
 python3 -m experiments.ink.extra
 python3 -m experiments.ink.details
 python3 -m experiments.ink.report
)
```

## Protocol

15 full pages, 190 fixed lines, 8,940 normalized characters. Both remapped raw and previously enhanced crops checked pixel-for-pixel. Use the parent's Rust Sauvola on Lanczos 2× (101, k=.15) and average the four foreground decisions, not a max reduction. For ink fraction m and grayscale x in [0,1], A7 is `x + (1−2m)x(1−x)` = `m x² + (1−m)(1−(1−x)²)`. 50% is identity. A8 halves only lightening. A14 halves both. A15 uses 1× (51); A16 4× (201). A9 mixes x 50:50 with 1−m. A10 replaces 1−2m with tanh((gray−threshold)/32); A11 averages both signals. A4 global S; A5/A6 binary/coverage directly. A3 uses Hybrid V3 paper normalization without artwork-specific masks. A2 uses parent's page levels. Compare A7 to A3, A12 to A2, A13 to A1 to isolate guidance. Median incremental cost of high mask + coverage + A7 on these pages ~0.67s, informal, not a throughput benchmark.

All use the same decoder and frozen Eynollah split geometry. German Print A1 and Eynollah A0 reproduce the prior 190 normalized readings each. Bonn FP32 uses the existing MLX architecture with a temporary experimental codec adapter; both releases match prior CPU normalized strings for all 190 original, enhanced and per-line levels inputs. Not a production Bonn integration. The 61 February lines were selected because the original pair disagreed on digits, then provisionally checked against scans. The score compares exact sequences of digit runs; does not validate units or decimals. No independent held-out evaluation. This set favors alternatives to the original pair by construction.

| Input | GP edits | EY edits | Bonn Sep edits | Bonn May edits | GP / EY digit exact out of 61 |
|---|---:|---:|---:|---:|---:|
| A0 original | 49 | 34 | 212 | 202 | 36 / 33 |
| A1 existing OCR | 38 | 38 | 3127 | 189 | 23 / 43 |
| A2 levels | 50 | 34 | 134 | 107 | 43 / 47 |
| A3 paper | 36 | 39 | 169 | 114 | 43 / 48 |
| A7 guided | 36 | 36 | 2044 | 150 | 35 / 44 |
| A8 gentler paper | 40 | 36 | 294 | 115 | 42 / 46 |
| A9 direct blend | 48 | 45 | 292 | 118 | 39 / 49 |

A3→A7 fixed 1 and spoiled 9 digit sequences for GP, fixed 2 and spoiled 6 for EY. On A3, at least one primary reader had the correct digits on 59/61; both agreed correctly on 32, neither agreed incorrectly. This is not a deployable 59/61 result: an oracle is needed to pick the correct one. For 35 lines on four pages, 2× vs 4× guided GP/EY edits were identical (3/2); 1× gave 2/2. Limited statistical power.

For layout rerun all production views and merging on scans 02,09,10,19,20,21. One-to-one maximum-cardinality IoU ≥.5 then maximum IoU. A3 retained 923/935 previously eligible boxes; A7 905. Unmatched new boxes rose from 319 to 658, especially on graphical pages. A2 retained 919 vs A12 903. Neither a lost match nor an additional box by itself proves a missed line or false positive. No new manual layout ground truth. The full-page layout comparison is stability, not recognition accuracy.

## Reading preference and follow-up: early ink

**Ury's visual preference:** keep A6 (Coverage 2×) on the shortlist for the human reading edition, independent of OCR performance. This is not a curve. Normalize paper (A3), upscale luminance 2× with Lanczos, run Sauvola (101, k=.15), then display each 2×2 cell's mean as grayscale: 0/1/2/3/4 ink samples → 255/191/128/64/0. This preserves a five-level antialiased edge without any original grayscale mixed back in. Compare on text before considering use on artwork.

A17 and A18 use the same four decisions but pivot at 1/8 rather than 1/2. With zero coverage apply the original lightening curve. For m ≥ 1/8, interpolate by (8m−1)/7 from normalized x to x² (A17) or black (A18). At input 128, outputs for A7 are 192/160/128/96/64; A17 192/119/101/82/64; A18 192/110/73/37/0. The neutral pivot is interpolated, not itself a possible 2× coverage value.

On the same 190 lines, GP/EY/B24/B25 edits were 41/40/1782/138 for A17 and 51/54/2830/179 for A18. On 61 disputed lines exact digit runs were 39/46/9/32 and 36/47/5/28 respectively. Compared to A7, both improve the primary readers' digit scores but worsen their overall edit counts. No new layout runs. To extend a completed original M3.5 run, run `python3 -m experiments.ink.early`, then repeat both recognition commands and report above. Fresh full runs include A17/A18 automatically.
