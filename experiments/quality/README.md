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
