# N2 · Whole-page orientation before layout

Two known sideways development scans, not blind orientation detection. Keep the visual pipeline, L3 and production settings unchanged. From the root with the M5 scans, weights and Rust decoder:

```bash
source kraken-env.sh
python3 -m experiments.orientation.pilot 39
python3 -m experiments.orientation.pilot 9
python3 -m experiments.orientation.report
open tmp/orientation/index.html
```

Losslessly transpose the stored pixels into four working PNGs before ImageMagick auto enhancement and `simple` dual OCR. In `tmp/orientation/<manifest row>/<degrees CCW>/`, `lines.json`, ALTO and review use working coordinates. `native.json` maps boxes back to original exclusive pixel edges; IDs are local to each run. All 605 mapped crops reproduced the corresponding working pixels exactly after turning. Both 0° controls reproduced M5 IDs, boxes, raw readings and conflict flags (120/120).

| Row | CCW | Lines | Conflicts | Agreements with ≥10 alphabetic characters |
|---|---:|---:|---:|---:|
| 39 | 0 | 119 | 115 | 0 |
| 39 | 90 (upright) | 195 | 138 | 37 |
| 39 | 180 | 86 | 85 | 0 |
| 39 | 270 | 201 | 198 | 0 |
| 9 | each of four (270 upright) | 1 | 1 | 0 |

For each pre-existing mixed reference, compare the single line covering the largest fraction of the anchor. Normalize with `fraktur_ocr.review.normalize` and test substring containment. No stored-orientation hits. Upright EY contains 3/4 and GP 2/4. Both miss **Veilchenduft** (39.15), though its line is now found. Both recover **Oberhessische Charakterköpfe.** (9.0) but disagree on the following credit. These are selected fragments, not line accuracy or automatic admission evidence. No new removal permissions.

Most detections would choose the wrong turn on 39; full-line agreement cannot distinguish any turn on 9. Next test a cheap, local orientation screen with an abstain option on upright controls and artificial rotations. Compare sparse caption evidence separately. Reserve full-page reruns for likely failures. Keep genuine mixed-orientation regions and page curl separate from whole-page correction.

## N3 · Stop at selective review

Run `python3 -m experiments.orientation.screen` with the M5 corpus and OCR outputs, Tesseract 5.5.6 and osd data. The audit writes `tmp/orientation/screen.tsv`. It uses a grayscale thumbnail with longest edge at most 1800 px, 200 dpi hint, one OSD thread per process, four workers. No production dependency. Median 0.57 s per probe including PNG encoding and subprocess, excluding scan loading and thumbnail creation.

A cheap review trigger from already available OCR: at least 10 detections but zero agreeing lines with at least 10 alphabetic characters. Only row 39 of 60 originals triggered. For research, probe **all** 60 scans with OSD regardless of trigger. Only propose a 90° or 270° clockwise correction at confidence ≥5 (OSD units, not probability). Row 39 alone qualified: 270° CW at 9.55, equivalent to the successful N2 turn. Row 9 was too sparse for the trigger and OSD guessed 180° at 0.47. The two blank pages returned no orientation. Do not trust raw half turns: OSD suggested 180° on 17 originals, including row 9.

Synthetic controls: rotate thumbnails of the 16 non-pattern validation pages, treating their stored orientation as upright per the mixed reference protocol. No new recognition on those turns: the gate column describes the original only. Of 32 sideways trials, raw OSD got 21 directions right. The conservative rule proposed 5 correct, 0 wrong and abstained on 27; the 5 hits came from just 3 pages. On 16 upside-down trials OSD got 8 right, with no proposals by design. These are correlated controls, not estimates of end-to-end recall or safety.

Recommendation: when an OCR collapse already warrants review, offer a suggested turn and rerun once after confirmation. Do not sweep every page, automatically replace originals, or build special recovery for isolated rotated captions. Revisit only if recurring failures justify it.
