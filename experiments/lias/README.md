# LIAS screen · four February Phase M pages

**Use local separator evidence as a warning, not a partition.** The clearest win was on 10: a printed rule below `Nr. 25. Trag⸗` argues against continuing down to `Bezugsquellen`; the right column starts `unterrock.` This supports the existing M join, not a new correction. No method here resolves the hardest around-art jumps better than M.

## What is available

[Sun et al., TPDL 2024](https://hal.science/hal-04710048v1), §§3–6, Tables 1–2 (also `tmp/flow/m4-lias.md`). LIAS constructs a paragraph graph from morphology and nested horizontal/vertical separator scans. Paragraph centroids are assigned to cells by nearest surrounding separators; link within cells and from near the bottom left side of a vertical divider to near its top right side. Then **remove** edges by learned same-article classification (hmBERT, additional Transformer, mean pooling, pair vectors and absolute difference, optional location features). This is article clustering, not global reading order or immediate line succession. Manual paragraph annotations; NewsEye Finnish NLF (200 pages) and French BNF (182), not Austrian German. Reported LIAS article AR-F1 .957/.919, mPPA .719/.588; not transferable seam scores.

[Author repository](https://github.com/WenjunSUN1997/seperator_ar_sep/tree/f84d5b4fb1d871efe92567c65dfb5d3f3c38e7f3): no trained task weights in this tree or [GitHub releases](https://github.com/WenjunSUN1997/seperator_ar_sep/releases), no root license or setup instructions found. `article_segmentation/train.py` names `dbmdz/bert-base-historic-multilingual-64k-td-cased` (backbone only), defaults to GNN, Finnish and cuda:2. At this revision line 39 breaks before every optimizer step; the linear path also lacks `test_dataloader` for validation. `model_config/sep_model_linear.py` specifies two attention heads vs four in paper. Not turnkey; no training, semantic inference or full LIAS reproduction here.

## Local test

**Author code actually run:** unmodified `seperator_detection/algorithm_based.py:270` (`split_link_by_name` and original XML reader) at native resolution. Binary threshold 200, invert directional dilations with kernels 1.2√dimension, OR masks, scan 60 px windows at stride 30 and 70% coverage (paper reports stride 60, 75%), group and sort by `(center_x // 600, center_y)`, add divider links. `probe.py` adapts **inputs**: one synthetic TextRegion per L3 unit, union rectangle, concatenated M transcription, dummy article ID required by XML reader (not used to link). Original reader skips units with fewer than three space-separated fields: 102/116 retained. Record directed construction pairs before upstream stores an undirected graph. No interpreting direction as a trained prediction.

**Our alternative**, `check.py`, keeps short units. Uses L3 IDs for within-unit endpoints, not M seams. First propose nearest down from terminal to initial line (gap −0.5 to 2 median line heights, ≥50% overlap of narrower line). Veto if a horizontal dark run ≥6 heights occurs between centers near overlap. Otherwise if no clear down edge, try a rightward column reset: require ≥5 source rows co-occurring with target rows, ≥80% with a moving text-free gap >½ height (box geometry, not blank pixels), target starts higher; take leftmost by median start x. One proposal per source at most. `no_rule` omits pixel veto. All heuristics exploratory on these pages.

**M cross-unit seams present / total directed proposals** (not precision; unmarked pairs are not negatives). `sequence` simply takes next unit by first line ID. Each M pair was checked to be terminal→initial. Same frozen inputs, selected positives, no independent labels.

|page|M|author graph|sequence|down|no_rule|local|
|---|---:|---:|---:|---:|---:|---:|
|03|4|1/14|3/22|2/9|2/12|2/9|
|09|2|0/15|1/21|1/8|1/10|1/10|
|10|2|1/1|2/4|0/2|1/3|2/2|
|19|6|3/53|6/65|6/43|6/46|6/45|
|total|14|5/83|12/112|9/62|10/71|11/66|

- **03:** upstream drops `beide` (62), losing 61→62 and 62→63. Local restores only the latter; the first crosses 304 px of art. Both methods route 80 to caption 117 instead of M's 84 across a column reset.
- **09:** 17 `aus⸗` →33 `gestatteten` jumps 618 px past art/captions with just 24 px horizontal overlap. Upstream goes to monogram 18, local to 133 (new numbered item). Upstream also drops 50 `Nr. 113.`.
- **10:** dense illustration triggers 12 internal full-width horizontal cuts upstream; upper-left unit union includes wide heading, putting its centroid over the art. Only 129→130 linked. Local recovers 52→53 via moving gutter and 129→130 via rule veto then reset. Both already consecutive by ID. Inspect `tmp/lias/crop10.jpg`.
- **19:** all six M seams are short down steps. Upstream vertical cuts inside pattern drawing, none at instruction columns around x=8100; misses 231→232 and 259→260 (600 px buckets separate short endings), drops 120. Local sees real form rule below 285 (`tmp/lias/crop19.jpg`); not evidence of comprehension of pattern labels.

Only 2 of 10 local reset proposals are marked M seams. Four M seams lost to upstream text filtering alone. Don't use either graph as a hard candidate set. Next test divider vetoes vs caption/heading cues and lexical continuation with independently marked alternatives and abstentions on unseen issues.

## Reproduce from root

```bash
(
 set -e
 source kraken-env.sh
 export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
 mkdir -p tmp/lias
 # Skip clone if already present. probe checks HEAD.
 test -d tmp/lias/upstream || git clone --depth 1 --revision=f84d5b4fb1d871efe92567c65dfb5d3f3c38e7f3 https://github.com/WenjunSUN1997/seperator_ar_sep.git tmp/lias/upstream
 python3 -B experiments/lias/probe.py 03 09 10 19
 python3 -B experiments/lias/check.py | tee tmp/lias/check.log
)
```

Serial CPU, OpenCV capped at two threads. Clone used here was `--depth 1` at the pinned HEAD (older Git without `--revision`: omit that flag if tip unchanged). Existing `tmp/lias/pageNN/` has upstream full-resolution `final_lines.png`, `final_link.png` (centroid edges), `graph.json` (zero-based unit indices), `check.json` (L3 line IDs). Check alone reuses these results. Optional detail crops above are native scan windows 10 `(1090,3360,1720,3520)` and 19 `(7350,5380,9000,5550)`. No pickle loading required.
