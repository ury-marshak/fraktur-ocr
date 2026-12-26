# Folio-only gaps against raw detections

**Do not automatically add Folio-only boxes as lines.** Of all 54 wide extras, 10 showed new readable print, all in advertisements on development pages 10 and 13 (including repeated product artwork); all 20 validation wide extras were non-text. The two genuine validation gaps seen were **shorter pattern labels** `51:0` Fig. 116 and `51:13` Fig. 125, not body lines. No ordinary running text, standalone illustration caption or technical instruction was found missing in this inspection. This is not a bound on undetected text.

| Split | Raw | Folio | No raw overlap | Wide ≥5 | Mid [2,5) | Short <2 | Inspected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 7864 | 9114 | 1651 | 34 | 146 | 1471 | 96 |
| Validation | 4361 | 4214 | 683 | 20 | 58 | 605 | 58 |

Bands use width/height. Below: **new / repeat / fragment / negative** among inspected boxes, not unique lines. New requires at least one legible word or numeral not in raw, including rotated, curved or embedded copy. Repeat = redundant boxed print (e.g. `39:17` sideways digits or `19:318` part of an ad); fragment = clipped new letters/marks without a usable word; negative = no text (including borders, chess diagrams, stitches, hatching and even `23:0` on blank paper). `8:168` is an inscription in artwork, not body text. `10:297` and `13:208` both show Bond Street in similar ads. Even a new word does not imply a usable OCR crop.

| Manifest category | Dev | Validation |
|---|---:|---:|
| ads | 11/2/3/5 | 0/1/0/6 |
| blank | 0/0/0/1 | – |
| cover | 0/0/1/10 | 0/0/2/9 |
| fashion | 0/0/1/15 | 0/0/0/14 |
| low-contrast | 0/1/1/0 | 0/0/0/3 |
| pattern | 0/0/0/1 | 2/0/1/1 |
| prose | 0/0/0/5 | 0/0/0/12 |
| technical | 0/0/0/6 | – |
| unusual | 0/0/0/2 | – |
| wrap | 1/0/1/29 | 0/0/0/7 |
| Total | 12/3/7/74 | 2/1/3/52 |

## Prior visually transcribed anchors

On the 125 selected rectangles in `experiments/mixed/boxes.json`, raw covered **80/81 dev, 44/44 validation**, Folio **66/81 and 34/44**, combined **80/81 and 44/44**. Raw misses only `39.15` (Veilchenduft); Folio gains one dev anchor from joining fragments (`13.0`, 49% best → 96% union). Nine of Folio’s ten validation misses are on pattern sheets. Coverage is geometric, **not recognition**: e.g. `9.0` is covered after rotating geometry but the unrotated OCR reads `Kur   7.` rather than the caption. These legibility-selected strips cannot measure full-page recall, splits outside their spans or reading order.

Use `experiments/folio/trace_gaps.py` loose overlap against all `lines.json` boxes, before eligibility. For anchors only, rotate detector boxes into reference space (9 clockwise, 39 counterclockwise); require loose overlap, detection height 0.4–1.8× reference and ≥80% of reference width covered by the clipped union of qualifying intervals. Loose matching can hide merged rows or partially missed lines. Both detectors can miss the same material.

## Audit trail

Run `source kraken-env.sh` then `python3 -Bm experiments.physical.gaps development sheet` and likewise `validation` from root with the existing done receipts and Folio cache. Basename match, verify hashes in metadata. Rules and script frozen before validation inspection (`tmp/physical/gaps/frozen.txt`). Hash-rank page:zero-based Folio index per split/category/band, take up to 4 wide, 3 mid and 1 short (44 dev and 41 validation; 5 and 2 new). Supplement without duplicates: longest ≥2 per page if not sampled, remaining wide up to 30, then longest remaining non-wide beside an aligned raw line per page. Not representative of all extras; wide stratum exhaustive here, short heavily undersampled.

`experiments/physical/gaps-development.tsv` and `experiments/physical/gaps-validation.tsv` give visual notes and adjudications. Local contact sheets (red Folio, blue raw), all coordinates, anchor results and decision logs under `tmp/physical/gaps/{development,validation}/` (`sample`, `top`, `wide`, `near`; `extra.json`, `fixed.json`, `pages.json`). Single visual pass with text-only OpenRouter `~perplexity/pplx-decider-latest` categorization of notes and local visual adjudication; no external images, no production dependency. Wider context corrected the reading at `8:168` to BAYERN. Colon keys are not decimal anchor IDs.
