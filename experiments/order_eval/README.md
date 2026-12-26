# Scan-first order screen · February 1913

**Keep Phase M's order as the baseline. Don't equate passage breaks with article ends.** Of 90 continuation pairs with both anchors matched, 89 are consecutive in M's sampled order but only 45 are in the same M passage. On pattern sheet 19 those numbers are 35 and 1. Test article grouping above passages before replacing the sorter. Not a held-out issue or a production accuracy estimate.

## Protocol

I inspected scans 03/09/10/19, zoomed crops and geometry only (no recognized text, orders, model results or flow notes), then froze `experiments/order_eval/gold.json` (SHA256 `abc1000e4e71bfae5cecac84871a1af576ebdabd674e503f0a18eb7874e8f535`). One visual annotator, no second adjudication. Each point is xy after isotropic scaling to 850 px width. Each named array in `articles` is ordered; JSON key order is irrelevant. Treat individual notices/numbered sheet entries as separate items, but 10's continuous numbered illustration key as one listing distinct from prose and credits. Last anchor means STOP within this page's sample, not necessarily end of publication text. Captions, monograms, etc. compete for next position, never serve as sources. No cross-page scoring.

161 anchors: 96 continuation queries, 44 stops, 21 distractors. Require point inside fixed L3 row box, closest vertical center, reject duplicated rows. Five unmatched (including one distractor); no re-labeling. Sparse **projected** adjacency means no *other sampled, matched* anchor in between; neither exact next OCR line nor proof all intervening text belongs. Gaps can hide errors. Missing endpoints cost recall. Gold is independent of predictions; selection of hard pages, protocols and analyses are exploratory.

| Order | Points /161 | Forward / both | Adjacent /96 | Adjacent on shared 46 | Adjacent cross-unit /25 |
|---|---:|---:|---:|---:|---:|
| y then x centers |156|87/90|26|12|4|
| L3 numeric row ID |156|90/90|88|44|23|
| M passages flattened |156|90/90|89|45|24|
| PP-DocLayoutV3 |94|45/46|37|37|6|
| Eynollah probe |156|89/90|84|42|19|

Shared = both endpoints covered by all arms, not identical intervening candidates. Cross-unit = matched endpoints in distinct L3 units. PP uses existing whole-page .35 detections, highest-confidence non-image/picture/table polygon containing row center, reading rank then y/x; 13/67 anchors on 19. Missing detections can *improve* projected adjacency. E uses `experiments/flow/order.py` mask convention on all rows, batch one. Both directions of every pair among units represented by anchors (13/18/5/34 units). Sort by number of wins (higher directional score), ties by topmost center then unit ID, within unit y/x. This is a custom aggregation on a sample-dependent candidate set, not upstream PAGE. Direct 0.5 direction test: 24/25 consistent and correct, but reversed 03:80→84 (column return “der hintere / obere…”). No evidence to override M.

* 03 rows 45→61: M interposes the Nr. 6 caption; PP gets sampled adjacency. 09:17→33 (“aus- / gestatteten”) M skips the monogram correctly; both alternatives interpose the Nr. 101 caption. 10:52→53 all three get the wrap; 128→130 in the key stays adjacent in M but crosses a passage boundary.
* Post-hoc check of successive numbered openings (03,09,19): ascending M and L3 36/37, E 35/37, PP 12/13 covered. Thus local continuation alone misses some global misordering.

## Flow proxy

Predict a link only if projected next point shares the M passage (or, as crude controls, L3 unit / PP detection); otherwise STOP for covered sources. These are **not** native article predictions. Contamination = links to a different item, including distractors. STOP can be trivially inflated by fragmentation or missed candidates.

| Gate | Exact / emitted | Contamination | Stops correct / covered of 44 | Cross-unit links correct /25 |
|---|---:|---:|---:|---:|
| M |45/48|1|41/42|6|
| L3 unit in ID order |65/84|17|25/42|0 by definition|
| PP detection |23/23|0|18/18|1|

**Known annotation defect:** post-run scan audit (`tmp/order_eval/check.jpg`) shows the first red point 19 `9:0` is still inside entry 8. Left frozen. Excluding the two affected source queries (`8:2`, `9:0`) removes M's only apparent contamination: 45/47 links exact, two skip unmatched anchors on 09. L3 becomes 65/83 with 16 contaminations. Re-annotate before reuse. On 03/09/10 alone, M gets 44/60 exact links vs 54/60 projected adjacencies, including 6/8 vs 7/8 matched cross-unit transitions.

## Reproduce from root (existing local artifacts)

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mkdir -p tmp/order_eval
PYTHONPATH=tmp/line-search/runtime .venv/bin/python -B -m experiments.order_eval.probe >tmp/order_eval/run.log
.venv/bin/python -B -m experiments.order_eval.score >tmp/order_eval/result.txt
```

Reads `tmp/phase-m/page*/{scan.jpg,reading.json}` for four pages, `tmp/flow/pp.json` and `tmp/flow/order.onnx`. Scan hashes checked. `tmp/order_eval/{03,09,10,19}.json` directional scores, `tmp/order_eval/decisions.json` per-query trace (`item:zero-based-index`), `tmp/order_eval/result.txt` per-page metrics. CPU only, two ORT threads; no OCR rerun.

Next: new issues with double-marked boundaries and forced alternatives, including interrupted text and cross-page links. Compare full [Eynollah](https://github.com/qurator-spk/eynollah) CLI `machine-based-reading-order` with PAGE line segmentation and complete layout context vs heuristic on the same PAGE. [LayoutReader](https://huggingface.co/hantian/layoutreader) would isolate box order, not stops (CC-BY-NC-SA-4.0); neither Eynollah package nor Transformers installed here. [Berlin SBB](https://zenodo.org/records/20265989) has 167 three-page sets with manual article annotations: split by newspaper/triple and score article merges, splits and page transitions; Eynollah-derived input order is not blind reference order. Based on local `tmp/flow/{eynollah,layoutreader,m4-sbbdoc}.md` and `experiments/flow/M4_RESEARCH.md`; no new full pipelines or Berlin runs.
