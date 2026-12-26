# Newspaper hierarchy screen · frozen February 1913

**Keep the lines and existing order.** Test column membership and title boundaries as *soft evidence* for candidate links, not as a replacement permutation or hard partition. A concrete alternative detector exists; no verified turnkey Tiramisu or learned newspaper successor checkpoint here.

## What is actually released?

- [Towards Hierarchical Structure Understanding of Newspaper Images, v1](https://arxiv.org/html/2607.15082v1) §§3–7: METS logical groups + ALTO physical boxes/transcripts → banner and ordered sections → articles with separate head/body block sequences. [La Liberté](https://huggingface.co/datasets/Teklia/Newspapers-finlam-La-Liberte) is **one French newspaper**, 1,350/75/75 issues (7,957/446/433 pages). It provides zone polygons, text, classes, order, article and section IDs. Distinct from [multi-title FINLAM](https://huggingface.co/datasets/Teklia/Newspapers-finlam). HF API tags both MIT, ungated; not independent clearance of underlying scans. [Evaluation scripts](https://gitlab.teklia.com/adr/newspaper/evaluation) say MIT.
- Bottom-up: YOLO26 at 1024, threshold .2 + NMS; fine-tuned LayoutReader consumes normalized boxes, predicted class IDs and OpenCV LSD separators, **not OCR or pixels**. Start a new article/section at runs of corresponding titles. [Base LayoutReader](https://huggingface.co/hantian/layoutreader) is CC BY-NC-SA 4.0, not their fine-tune. Top-down TIRAMISU: Swin → transformer decoder, class/box/token heads. Four prompted passes emit section, article, block then full token content, using first blocks/tokens as anchors. Synthetic French pages dominate even late training (real fraction ramps 1% to ~40%). Missing a parent loses its descendants. Ads/free ads excluded; no demonstrated German Fraktur, pattern-sheet or cross-page linking transfer.
- Paper reproducibility links [Tiramisu training/generator repo](https://git.litislab.fr/tiramisu/tiramisu-newspaper-articles-extractor), which returned **sign-in** anonymously. No code license or weights verified there. No matching author release found via [Teklia model list](https://huggingface.co/api/models?author=Teklia&limit=1000), HF name searches `tiramisu-newspaper` / `finlam`, or paper links for the trained YOLO, LayoutReader or Tiramisu. Not proof none exists.
- **Separate public detector:** [storytracer/cuttlefisher](https://huggingface.co/storytracer/cuttlefisher) [API](https://huggingface.co/api/models/storytracer/cuttlefisher) lists ungated MIT-tagged `best.pt` and `phase2/best.pt` (revision `adc5fc0994b48a2c20b0cc945abd57590d787801`). YOLO26m 1280, 13 classes; phase 1 multi-title FINLAM only, phase 2 adds La Liberté. On its multi-title test, article-title AP50 .795/.783; [phase 1 title-run test](https://huggingface.co/storytracer/cuttlefisher/blob/main/article_rule_test.md) with **gold zones and order** gives pairwise same-article micro-F1 .584 predicted vs .633 gold classes. Multiple/missing titles limit the rule even with oracle inputs. Try phase 1 only as a title cue after checking Ultralytics/base obligations and trusted loading; no Ultralytics in project venv, no `.pt` loaded.
- Paper tables 1–4, bottom-up vs top-down: block mAP50 72.27 vs 39.14, surface article F1 80.39 vs 70.69, block BLEU 87.20 vs 73.31, article BLEU 97.08 vs 97.43 (%); CPU 1.66 vs 57.03 s/page on i5-12450H. **Block BLEU compares class sequences regardless of position**: swapping two text blocks can be invisible. Their article Jaccard is a count ratio, not membership accuracy. Neither measures next-line or split-word recovery.

## Institutional Newspapers

[AGPL-3.0 pipeline](https://github.com/institutional/institutional-newspapers-pipeline): single-class crops (not lines or article links), Tesseract words + VLM OCR, combined text/image crop types, CPU step 10 reading ranks, other enrichments. [Segmenter](https://huggingface.co/institutional/institutional-newspapers-segmenter-yolo26x) YOLO26x (960 inference, 47,485 instances / 1,020 Boston Public Library scans) and [image classifier](https://huggingface.co/institutional/institutional-newspapers-crop-classifier-image-yolo26m-cls) both list `best.pt`, **auto-gated**, IDI noncommercial, commercial affiliation/use requires contact first, no redistribution, derivative restrictions and attribution. Not covered by code license. [Text classifier](https://huggingface.co/institutional/institutional-newspapers-crop-classifier-text-model2vec) is different: HF API ungated MIT, `model.safetensors` + `pipeline.skops`, 185,900 annotated BPL crops, six broad types including Content and Section heading, no successor labels. No German validation established. Metadata checked via `https://huggingface.co/api/models/<owner>/<repo>`; no signups, acceptance or weight downloads.

**Important implementation detail** ([order source](https://github.com/institutional/institutional-newspapers-pipeline/blob/ec0124cd7200966d46888e001140b55585a51ca1/utils/get_reading_order.py), [constants](https://github.com/institutional/institutional-newspapers-pipeline/blob/ec0124cd7200966d46888e001140b55585a51ca1/const/__init__.py)): HDBSCAN on x-centers of Content crops ≤1.4× width Q25, nearest-column assignment for other narrow crops, wide to overlapping column with most boxes above. But **final stable sort reorders the entire page** by left-edge bucket (10, 12 if >40 crops, 15 if >80), y-center (visuals: top), then lowercase-start flag. Earlier clustering survives only on exact key ties.

## Local replay

From root, existing venv (sklearn 1.7.2), CPU ≤2 threads per pool. Uses `tmp/phase-m/page*/reading.json`, `tmp/flow/pp.json`, existing polygon assignment; no page pixels or network. Assertions check full permutations, 29 seams and original PP counts.

```bash
mkdir -p tmp/hierarchy
.venv/bin/python -B -m experiments.hierarchy.probe >tmp/hierarchy/results.txt
```

`tmp/hierarchy/orders.json` lists permutations; `tmp/hierarchy/pairs.json` gives signed rank differences (PP IDs are 1-based input ranks). 11 pages, 341 L3 unit rectangles enclosing line boxes vs 364 PP regions including intervening nontext. Independent approximation, not upstream inference: all units treated as Content, PP `text` as Content and `image` visual, first assigned line for lowercase; sklearn HDBSCAN min cluster 2/min samples 2 incl. self vs contrib 2/1, nearest mean for noise, one-column fallback. L3 input = first occurrence. Selected Phase M joins are forward by construction; counts measure **agreement, not accuracy**.

| Input / sort | next | later | reversed | same | missing endpoint |
|---|---:|---:|---:|---:|---:|
| L3 input |26|3|0|0|0|
| L3 columns before final sort |17|7|5|0|0|
| L3 final or buckets only |16|7|6|0|0|
| PP native |6|4|0|8|11|
| PP columns / final / buckets only (same counts, different links) |3|5|2|8|11|

Removing clustering before final sort changed **zero unit ranks**, only two PP ranks (page 13). Title-run approximation on native PP: `doc_title` splits 0/10 distinct covered joins, adding `paragraph_title` splits 1/10. No negatives; page 09 has zero such titles, so no ability to separate unrelated material there.

- 03:80→84 column reset: unit gap +2 → +1 clustered → +3 final. PP native +1. 09:17→33 `aus⸗ / gestatteten`: unit +6 → +12 → +10; PP +17 → +6 → +3. Still not adjacent.
- 10:52→53 and 129→130 `Trag⸗ / unterrock.`: both unit +1 clustered, +3 final. **Only one inferred column** on five units, so adjacency here does not demonstrate column discovery. PP misses at least one endpoint of the latter.
- 17:210→214 `Zu beziehen vom Verlag … und von allen Buchhandlungen.`: intervening publisher/address triggers a broad title cut (17 runs vs 3 doc-only). PP cluster +1 becomes −17 final. 20:133→134 `Stoff, 80 cm breit / (Abb. 114.)` jumps upward: cluster −2, final −1; reversal could flag a suspect seam, not necessarily an error.

Next: on held-out issues label actual successors, stops, same-article and caption relations separately. Compare candidate recall at fixed budget with/without column and title cues, preserving competing cross-art and upward-reset links. Do not gate OCR on detected parents.
