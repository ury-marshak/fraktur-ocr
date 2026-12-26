# Folio right-edge probe (review only)

Frozen 22:27 UTC 2026-12-26 after 40 development pages, before reading validation predictions. `recrop.py` SHA256 ead51ea85f9f70de841a6bebb68ce160efa497925a12836119ade57f093208fc. Use every done page and every baseline row with width ≥10 heights, `experiments/recovery/trim.py:clip_right` returning a shorter right edge, and batch normalized GP/Eynollah disagreement. No admission filter. Match by split/basename, verify receipt and Folio hashes. Pair two **unmasked original grayscale rectangles** (also raw for split-point selection) through the same Eynollah MLX FP32 pipeline, batch 4. Not a comparison with masked production OCR.

Audit every cut on original context (blue box, red cut ticks), counting loss of any genuine baseline text including punctuation, prices and composite labels; separate unrelated text (`other`) and ambiguity. Decision model `~perplexity/pplx-decider-latest` on individual context crops for triage only; inspect all visually, including predicted safe cases. Compare Levenshtein edits after `fraktur_ocr.review.normalize` on readable horizontal single rows on non-ad pages; target the original line, not surviving prefix, omit decoration. `recrop-audit.tsv` holds visual judgments and approximate references (# notes excluded from edit metric); not blind ground truth. Report paired edit changes, not whole-page CER.

Run from repository root after sourcing `kraken-env.sh`: `python3 -m experiments.physical.recrop development` (then `validation`), `python3 -m experiments.physical.recrop-score`. See `tmp/physical/recrop/{manifest index}.json` and `{index}-{zero-based id}-{before,after,context}.png`, `-decision.json` (one-time triage, not needed for replay).

## Result: reject automatic trimming

| Split | Pages | Rows | Geometry | Paired | Genuine loss | Other text | Clear | Scored rows / chars | Edits before → after | Better / worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Development |40|7864|59|33|29|0|4|13 / 615|22 → 98|4 / 9|
| Validation |20|4361|27|10|8|1|1|6 / 406|18 → 125|1 / 5|

Genuine losses / pairs by page category (edits on scored subset):

| Category | Development | Validation |
|---|---|---|
| Wrap |3/4 (7→48)|3/3 (4→38)|
| Fashion |6/6 (4→43)|1/1 (1→9)|
| Prose |1/2 (7→7)|0/0|
| Cover |0/1 (4→0)|0/1 (8→4)|
| Low contrast |1/1 rotated|1/1 (5→74)|
| Ads |18/19|3/4 plus separate price column|

No other pairs (including technical and pattern pages). Development ad losses cluster on a single polarity-changing ad (13 rows), but the failure repeats on ordinary lines. Validation 57-70 drops “hellste grüne Ton”, 57-145 drops “erhältlich.”, 47-110 loses [76,296] despite a safe classifier vote. 46-93 loses a long technical reference list; even excluding it edits rise 13→51. 43-9 loses ellipsis dots (closing quote already outside baseline). The only validation improvement among scored lines, 48-80, removes ornamental noise after a date; 45-91 discards adjacent ad pricing across a rule, not blank space. Shorter Folio boxes alone do not establish where genuine print ends. Counts are conditional on the selected lines, not an estimate of recoverable page text.
