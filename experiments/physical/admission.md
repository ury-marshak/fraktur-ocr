# Physical admission audit — 60 mixed full pages

**Keep L3; neither rescue rule is safe for automatic admission.** Broad is a small review queue that can recover captions; narrow misses detached labels. Neither proposed a row on any of the seven prose pages. No hierarchy, output edits or production model dependency.

| Split | Pages | OCR rows | L3 prose | Held | Replace preview | Broad additions | Narrow additions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 40 | 7,864 | 7,392 | 472 | 6,596 | 17 | 6 |
| Validation | 20 | 4,361 | 4,235 | 126 | 3,774 | 6 | 2 |

Existing `experiments/quality/units.py` windows, ask and classify_unit, with the L3 prompt's publication context generalized from 1913 to historical. Compared `experiments/recovery/budget.py` plan on original holds only. Broad: ≥3 letters, similarity ≥.55, GP entropy <.16. Narrow: an original admitted physical neighbor plus long, short or reference support (no cascading). Narrow happened to be a subset of broad here. Development completed and rules, rubric and sampling code frozen in `tmp/physical/admission/freeze.json` before validation predictions were read; hashes rechecked. 863/508 distinct requested text windows per split, one shared, 1,370 cached OpenRouter `~perplexity/pplx-decider-latest` text decisions via Code Mode. No scans sent for L3.

## Native crop review

All additions plus a page-stratified sample of other holds covering each category with holds: highest letter count, then up to three more by fixed hash order per page. 151 small native crops screened by the same decider and individually inspected against the OCR; final judgments in `experiments/physical/admission_review.json` (manifest index-line ID). Usable = meaningful and faithful apart from spacing; repair = real print but transcription needs work; fragment = partial or isolated glyph; nontext includes drawing marks, even informative chart symbols. Counts overlap between rules, not with other holds.

| Split / review set | Usable | Repair | Fragment | Nontext |
|---|---:|---:|---:|---:|
| Dev broad | 6 | 10 | 0 | 1 |
| Dev narrow | 3 | 3 | 0 | 0 |
| Dev other holds (75) | 4 | 20 | 16 | 35 |
| Validation broad | 0 | 4 | 1 | 1 |
| Validation narrow | 0 | 1 | 1 | 0 |
| Validation other holds (53) | 4 | 6 | 11 | 32 |

- Broad alone found faithful Fig. 22 and Fig. 6 (1-179, 2-180), but also a technical-page margin mark (18-25). All six development narrow proposals were ads. In validation both rules proposed a puzzle fragment (43-300) and a misread ad (58-207); broad also proposed a masthead (48-78), chart circles (50-27), a disputed superscript (50-217, OCR `Fig. 1e`, compare 50-37 and 50-203 for 1c) and a misread measurement label (60-243).
- Missed by both: two faithful `do.` entries (52-20/21), a ½ seen as `19` (52-50), page-curl instructions (28-106/112), sideways print (39: all 119 held, all four sampled sideways). Real ink is not a reliable transcription. Investigate orientation, segmentation and reference handling rather than loosening admission globally.
- Not page recall, CER or an estimate of total missed text: no audit of absent detections or all admitted errors; deliberately uneven sampling; tiny queues; no validation page in the technical category. No independent human gold. `replace` is preview only.

## Artifacts / replay

`tmp/physical/admission/{idx}.json` maps string line ID (zero-based) to classify_unit fields, unit start, `near` admitted IDs for holds, and `broad`/`narrow` additions. Index is one-based in `tmp/corpus60/manifest.tsv`, matched by done receipt basename and SHA. `{split}.json` holds page counts, `{split}-stats.json` category totals and audit counts, `{split}-review.json` crop keys and OCR, `{idx}-{line}.png` target outlined red.

With `source kraken-env.sh`, run `python3 -m experiments.physical.admission development`; only for pending work run `experiments/physical/admission.js` in Pi Code Mode and repeat the Python command. Run `python3 -m experiments.physical.admission_visual development`, then `experiments/physical/admission_visual.js` in Code Mode with `const split='development';` prepended for crop screening. Inspect crops and record judgments. `python3 -m experiments.physical.admission_summary development` replays counts; append `--freeze` only on a fresh run. Then repeat for validation without `--freeze`. Cache is specific to this corpus, OCR, prompt and rules; use an empty output directory for any new experiment. Model results may vary.
