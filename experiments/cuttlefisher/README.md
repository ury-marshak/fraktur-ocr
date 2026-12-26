# Cuttlefisher · six February 1913 scans

**Do not shortlist either as a whole-page segmentation gate or article grouper here.** At .35 phase 1's only two ARTICLE-TITLE boxes map to the same order-form heading, “Bestellschein für Normalschnitte.” (19:275 and 20:245), not to a useful set of item boundaries. No title boxes at all for phase 2. These are detections, not OCR, order, hierarchy or links. Keep M order and lines. Phase 1 at lower confidence might warrant a crop-scale test on sheets only, with human labels for merges, splits and headings before integration.

## Release, trust and reproduction

[Card](https://huggingface.co/storytracer/cuttlefisher), [file hashes](https://huggingface.co/api/models/storytracer/cuttlefisher/tree/main?recursive=true), [metadata](https://huggingface.co/api/models/storytracer/cuttlefisher), [upstream code](https://github.com/storytracer/cuttlefisher): public ungated YOLO26m, 13 classes, phase 1 FINLAM multi-title, phase 2 FINLAM plus La Liberté. **License conflict:** card MIT and author repo says MIT; [base YOLO26](https://huggingface.co/api/models/Ultralytics/YOLO26) and installed Ultralytics wheel metadata AGPL-3.0, and BOTH serialized checkpoints themselves say `AGPL-3.0 (https://ultralytics.com/license)`. Do not assume MIT-only rights. Resolve base/derivative, data and runtime obligations before redistribution or deployment. No gated models, accounts, page uploads or hosted inference.

From project root, existing .venv Python 3.13.11, torch 2.14.0, OpenCV 5.1.0, NumPy and project dependencies read only. Only added a local wheel, matching checkpoint version. Download once, then run locally:

```bash
set -eu
d=$PWD/tmp/cuttlefisher
mkdir -p "$d"
UV_CACHE_DIR="$d/cache" uv pip install --target "$d/orig" --no-deps --python .venv/bin/python ultralytics==8.4.146
base=https://huggingface.co/storytracer/cuttlefisher/resolve/adc5fc0994b48a2c20b0cc945abd57590d787801
curl -fsSL "$base/best.pt" -o "$d/best.pt"
curl -fsSL "$base/phase2/best.pt" -o "$d/phase2_best.pt"
/usr/bin/time -l /opt/homebrew/bin/bash experiments/cuttlefisher/run.sh >"$d/run.log" 2>&1
/opt/homebrew/bin/bash experiments/cuttlefisher/run.sh score >"$d/results.txt"
```

`infer.py` checks exact SHA256 from LFS on the in-memory bytes, audits globals against a fixed list of 20 reviewed class names, then uses CPU `torch.load(weights_only=True)` with that explicit allowlist. No unrestricted unpickling, auto-resolution of globals, model hub wrapper or auto-install. Full serialized modules, not safetensors; restricted loading and matching publisher hashes reduce, not eliminate, trust/resource risks. Do not extend to arbitrary weights. `run.sh` sets offline mode and local caches; no modifications to repository venv. `p1.json`, `p2.json`, `p1e.json`, `p2e.json` contain detections ≥.10 and timings; `p1-0.35.json` etc. contain assignments, counts and seam traces. Score also reads `tmp/flow/{pp,heron}.json`, frozen `tmp/phase-m/page*/reading.json` and `experiments/order_eval/gold.json` via existing helpers.

Direct unfused eval, RGB float32 /255, long edge 1280, centered pad 114 to stride 32, batch 1. The card says NMS-free but both checkpoints restore `end2end=False`; 8.4.146 `cfg/default.yaml` has nms null and `engine/predictor.py` selects end2end only for explicit nms=False. Tested both: **p1/p2** restored one-to-many head, class-aware NMS IoU .70 at .10 then score cuts; **e** forces one-to-one, no NMS. max_det 600. Not claiming bitwise CLI equivalence. Cross-check with 8.4.261 yielded identical summary counts. Apple M4 Pro, CPU two threads: 0.44–0.66 s/page including decode and postprocessing, 0.42–0.53 s forward incl. NMS where applicable, loads 0.10–0.16 s. 16.01 s wall for all 24 passes including imports; peak RSS 1.94 GB decimal. Single timing run under shared load.

## Segmentation proxy

Frozen eligible L3 row centers inside highest-scoring text-like box (exclude ARTICLE-ILLUSTRATION and ARTICLE-TABLE; captions, headers, ads etc. eligible), same `flow.compare.assign` polygon rule as cached comparators. Not ground truth recall, precision, IoU or proof of correct grouping. Seams = both endpoints covered / in same box out of 17 M cross-unit positives on these six pages. Points and pairs = covered anchors / continuations with both endpoints covered on the four independently marked pages, **not** order scores.

| Arm |03|09|10|19|20|21|Total|Seams both/same|Points /161|Pairs /96|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eligible |171|176|167|248|286|51|1099|17|156 matched|90 matched|
| PP .35 |164|173|115|40|2|30|524|9/5|94|46|
| Heron .40 |168|175|106|1|1|7|458|5/1|82|46|
| p1 .35 |12|3|27|59|5|2|108|3/2|22|6|
| p1 .20 |37|10|28|125|25|7|232|7/4|50|20|
| p1 .10 |48|19|39|202|41|10|359|8/4|78|31|
| p2 .35 |0|1|0|10|0|2|13|0/0|3|1|
| p2 .20 |0|4|5|29|0|5|43|0/0|10|3|
| p2 .10 |12|4|11|179|5|8|219|5/3|49|23|
| p1e .35 |11|1|22|51|1|0|86|1/1|21|5|
| p2e .35 |0|0|0|10|0|2|12|0/0|3|1|

At .35 p1 misses at least one endpoint of 03:80→84, 09:17→33, 10:52→53 and 129→130, and 20:133→134. At .20 only the first of these has both, in separate boxes. Large scale variation (9278×6342 sheets) and fashion illustrations vs training newspapers limit transfer. Lowering confidence can reward giant or spurious boxes.

## Grouping, not sorting

Use the frozen scan-first `order_eval` sample on 03/09/10/19, including distractors and known misplaced 19 `9:0`; unmatched targets cost recall. **Always keep the same M projected sequence** of all matched anchors, even outside boxes. Link the next sampled point only when gate passes. Box requires both in same assigned detection; title run starts at first assigned row of each new ARTICLE-TITLE in full M order and spans uncovered rows too. Neither is a learned article decision. Bad = different item including distractor; exact /96 continuation queries, cross = exact among 25 matched cross-unit continuations. Treat missing boxes as abstention, not evidence for STOP. No order gain possible by construction.

| Gate | Exact / emitted | Bad | Cross |
|---|---:|---:|---:|
| No gate |89/135|44|24|
| M passage |45/48|1|6|
| L3 unit |65/84|17|0|
| PP box |23/23|0|1|
| p1 box .35 |2/3|1|0|
| p1 box .20 |6/8|2|1|
| p1 box .10 |7/11|4|1|
| p2 box .35 |1/1|0|0|
| p2 box .10 |5/14|9|2|
| p1 title run .35, .20 or .10 |89/134|43|24|
| p2 title run all three |89/135|44|24|

Title rule blocks only one wrong link for p1, none for p2. Sparse projections can hide errors, and a single annotation defect matters at these counts. Selected pages, one issue, no independent dense block or title truth; don't generalize to other newspapers or use these thresholds as tuned production settings.
