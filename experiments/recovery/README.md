# Physical recovery pilot (February 1913)

Open `tmp/recovery/index.html` at scan 13. This is an additive review edition; the previous Phase L and M files remain unchanged. No article or subject hierarchy. Raw OCR, page ordering and removal permissions are not rewritten. Reviewed changes to line content and placement are in `experiments/recovery/review.json`, keyed by source hash, original boxes, readings and passage text. A future scan requires its own decisions, not blind reuse of these entries.

## Reproduce

With the saved Phase L3, M, M4 Folio, Bonn layout and tiled Heron outputs plus the isolated environments in those experiments:

1. `bash experiments/recovery/geometry.sh` adds Bonn maps for scans 13, 17 and 20 and tiled Heron boxes for 13 and 17. Skip if cached.
2. In the normal project environment run `python3 -m experiments.recovery.prepare` to prepare per-scan evidence, OCR pairs with neighboring text, and adjacent passage excerpts. No scans go to the classifier. Folio uses loose vertical and horizontal overlap. Bonn requires both text-like center and baseline support across half the width. Heron requires a text-like center in a tile. Missing maps are null, not negatives.
3. If not cached run `experiments/recovery/classify.js` in Pi Code Mode with `text(await run(0,31))` appended for this pilot. Check job part count first; indices are half-open. The model is OpenRouter Perplexity Decider. Reinspect any new candidates on the scan and update the review ledger. Keep separate directories when changing prompts.
4. `python3 -m experiments.recovery.report` generates the new reading desk, per-page eligibility, audit and reading exports, plus `tmp/recovery/translation-input.jsonl`. Rebuild only with matching trace and source. No translation is requested. Audit pair IDs refer to pre-repair Phase M lines. The printed-text score threshold of .20 queues inspection only; if a new candidate lacks a ledger record the report stops for review.

## Pilot findings

Of 790 held detections, 694 were screened (at least two alphanumeric characters in one reading or one with local context). Eleven reached review. Six verified recoveries: 13:160,164,196; 17:164; 20:66,228. Two grids, two duplicates and one repeated drawing label not inserted. Page 21 Folio B2 masthead was manually transcribed separately. 1,794→1,801 reading rows, 566 translation packets after merging interrupted passages. Old 1,496 removal candidates unchanged. No exhaustive recall estimate. Loose geometry matched 509 held rows with Folio, 333 with Bonn, 17 with Heron; coverage differs by detector. All four prior omissions on 13/17 had all three signals. The age fragment on 20 had only Bonn and Heron, Fig. 194 only Bonn. Geometry is not a veto or sufficient admission condition.

Of 526 adjacent passage pairs, 83 continuation, 438 stop, 5 uncertain; 14 continuation scores ≥.90. These are proposals, not measured accuracy. Example 13:140→141 is a strong connective fragment, but 17:159→160 links a salutation to the next sentence, which need not share a paragraph. No automatic merging. Retain the physical boundary and review evidence separately.

## M5 follow-up: local second look and bounded pair queue

Run `python3 -m experiments.recovery.budget --cap 4` then `python3 -m experiments.recovery.trim` in the project environment. Both are local experiments. The first creates `tmp/recovery/budget-4.json` and never calls a model service; the second runs local Eynollah on candidate recrops to `tmp/recovery/trim.json`. Use only the selected pairs for a future optional service queue, **not** the original exhaustive `classify.js` run. The cap governs this proposed follow-up only, not earlier L3 classification. Keep new candidates for review; no new automatic admission, merging or ink removal.

Broad additional eligibility (≥3 letters, similarity ≥.55 and GP entropy <.16) proposes seven: two ordinary (13:164, 17:164), two sheet (19:56, 20:66), three embroidery (21:103,150,431). Three match previously recovered rows; 19:56 is a repeated drawing label and all three on 21 are chart grids. Local second look requires an aligned admitted line, then allows a high-agreement long fragment despite entropy, a short supported reading, or a numbered reference in strong print context. Four ordinary candidates, two sheet candidates, no embroidery. All six match prior recoveries; this is a development replay, not held-out recall. The missing masthead has no raw row and cannot be recovered by relaxing L3. Prefer ordinary prose over graphic-specific tuning.

Folio-guided right-edge recrop only for long rows with aligned left edge and row center. Scan 13 lines 160/164/196: normalized edits 5→1, 8→0, 15→1 against previous scan review. The last line acquired an internal OCR error despite losing the noisy suffix. Never replace originals on this evidence alone.

526 adjacent pairs (not all combinations) had 83 cached continuation votes, 14 with probability ≥.90. Cap 2/4/8 per page leaves 18/26/40 questions and retains 4/6/7 high votes. Even uncapped the local text prefilter retains only 7/14. Four per page keeps 10/83 total positive votes. These measure agreement with classifier outputs, not correctness. Cap zero disables follow-up. Keep paragraph boundaries intact and provide neighboring context by default. Before deployment, test on held-out, full-page OCR with separately annotated ordinary pages, sheets and charts; existing mixed fixed crops lack the surrounding geometry.
