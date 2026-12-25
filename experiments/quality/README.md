# Phase L · February 1913 pilot

The production change is in `fraktur_ocr/layout/crops.py`: restrict horizontal joins using component height and run length. A large aligned gap seeds a vertical gutter; if at least four lines remain on each side, read down the left and then the right. Only the first qualifying pair per region is reordered. This is not general article reconstruction. Short fragments, lists and side-by-side tables need further validation. **Everything in this directory is experimental**: no filtering of batch JSON, ALTO or PDFs.

## Reproduce

Keep the original Phase K traces and prediction masks as the before sample. Use the source directory for the original February issue, not already leveled JPEGs. Use a separate output folder for another issue. From the project root in Bash:

```bash
source kraken-env.sh
issue='/Users/ury/work/load-wasche/data/1913/Illustrirte Wäsche-Zeitung - 1913-02  Ausg. Februar'
python3 -m fraktur_ocr.batch "$issue"/page{10,09,03,21,02,01,13,17,23,19,20}.jpg -o tmp/phase-l/final
python3 -m experiments.geometry.capture --batch tmp/phase-l/final --out tmp/phase-l --replay tmp/phase-k
python3 -m experiments.geometry.report --out tmp/phase-l
python3 -m experiments.quality.blocks
```

Run `experiments/quality/classify.js` in Pi Code Mode for new queues (OpenRouter, `~perplexity/pplx-decider-latest`; normalized German Print/Eynollah text pairs only, no images or file metadata). Skip if the matching `decisions.json` files already exist. Do not substitute missing decisions. Then:

```bash
python3 -m experiments.quality.report
python3 -m experiments.quality.page10
open tmp/phase-l/quality.html
```

The batch runs fresh inference. Replay is only for attaching component provenance; it verifies every resulting box, region and line count against fresh OCR. The geometry viewer `tmp/phase-l/index.html` is independent of eligibility. The quality viewer adds line coloring, tier filters and candidate removal. For a before/after on page 21, compare K4 → Simulate removal with Removal candidates → Simulate removal. The latter clips each region's K4 polygon to eligible line boxes and excludes intersections with held boxes. This flat fill can leave residual lettering. It is not a production replacement mask. Line IDs are local to a run, not stable across the fix.

## Experimental policy

Keep all lines. Split consecutive same-region runs into balanced blocks of up to 12. No block-level judgment on one or two lines. Skip classification for unanimous strong blocks. On other blocks ask for printed / mixed / noise. Of 265 classified blocks, 184 were called printed, 79 noise and 2 mixed. Only printed with probability ≥0.9 may promote lines. This is not a calibrated confidence or a ground-truth label. The model never rewrites OCR. Inspect per-line `eligibility.json` and per-block `decisions.json` in each page folder.

The nested flags in `experiments/quality/blocks.py` use edit similarity, mean CTC entropy, agreement on digits and support from surrounding lines. Search tolerates more disagreement and can retain short exact references; `search.txt` is a preview of selected raw Eynollah readings. Prose requires block evidence and consistent digits. Replacement also requires strong line evidence, at least five letters and ≥80% strong lines in the block. These are **candidates**, not translation or removal authorization. Text-only evidence cannot guarantee that a line box excludes artwork. Neither a high retention rate nor a low one establishes correctness.

## Findings

See `tmp/phase-l/summary.tsv`. For 11 pages, 2,221 → 2,584 raw detections and 1,150 → 1,412 disagreements. Splitting also multiplies artwork fragments (especially 02, 13 and 21). There are 1,779 search, 1,451 prose and 1,358 replacement candidates. On page 21 only 18/483 qualify for replacement, compared with 51 for search. Page 02 has 7 search candidates and none for replacement. The chart previews improve but held captions, isolated numbers and pattern-sheet listings still need review. Do not extrapolate to other years without an independently annotated sample.

Page 10: 114 → 168 detections, 83 → 74 disagreements. Ten paired rows across the illustration, hand-transcribed for this debugging case, yield 135 → 3 Eynollah and 37 → 3 German Print edit operations over 260 reference letters/digits. Compare each original row to the concatenated left and right outputs to isolate recognition from reading order. Case, spaces, punctuation and long s are normalized. This is an in-sample check, not an overall character error rate. Figure numbers still disagree (e.g. Abb. 7 read as Abb. 1). Next, validate on other issues and inspect technical references separately.

## L3 — recall-first translation input, independent of ink removal

Keep the original Phase L run as a baseline. With the traces, geometry and original classifier decisions above, run `(source kraken-env.sh && python3 -m experiments.quality.units)` to generate per-page `l3-queue.json` files. Run `experiments/quality/classify_units.js` in Pi Code Mode if new decisions are needed (the same OpenRouter classifier; only normalized OCR pairs and focus indices are sent). Run `(source kraken-env.sh && python3 -m experiments.quality.report --revised)`. Open `tmp/phase-l/l3-quality.html`. The original `tmp/phase-l/quality.html` is not overwritten. No layout or OCR inference required.

- `units.json` is a first pass at local logical text flows, **not** final paragraphs or article order. Same-region lines may reconnect over punctuation or out-of-flow detections. Stop at a column reset, a substantial gap, or inserted in-flow text. Original IDs, boxes, OCR order and excluded detections remain available. Unit IDs are region and first line, scoped to the page and run. The translation input preserves line breaks and marks held lines explicitly; do not translate those placeholders. No English has been generated.
- Classifier windows of up to 12 focus rows have two context lines on either side where available. Context overlap never duplicates a row in output. Exact strong agreement bypasses the model. Long lines can qualify on agreement ≥85%, at least 20 letters and German Print mean entropy below .085 despite uncertain Eynollah. Short lines may borrow evidence from nearby independent anchors, even across window boundaries. There is no minimum percentage of strong lines for an entire block.
- `l3-eligibility.json`: `prose` now means translation input, including lists and references. `search` is unchanged from Phase L. `replace` is only a stricter preview of K4 clipped to supported boxes. Digit disagreements keep both readings, mark review and prevent automatic covering, not translation. Pages with many weak lines can still contain genuine text. No threshold is a validated safety guarantee.
- In the viewer compare Previous prose, Translation input, New for translation, Check numbers and Text units. Click a region to see line IDs, unit boundaries, agreement and alternate readings for disputed digits. `l3-summary.tsv` retains the old OCR before/after columns; compare the last three columns to `summary.tsv` for eligibility changes.

Pilot: 534 flows; 341 contain translation input. 1,794 of 2,584 lines admitted versus 1,451 initially (+343, none lost), including 75 numeric-review cases. Search stays at 1,779 lines; removal preview 1,358 → 1,496. Page 10: 152 → 167 translation lines, 143 → 154 removal candidates. R3.130 contains 130–158 and 160–163; R5.159 remains separate. R4.164 is retained for translation with all four supplier lines under numeric review. These figures measure candidate coverage, not translation accuracy. Validate cross-column order, held captions and artwork safety on independent material before publication.
