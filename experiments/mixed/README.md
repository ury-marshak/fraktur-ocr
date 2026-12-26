# Mixed-source fixed-line screen

**Retain usual Eynollah (EY) as the fallback.** On validation either alternative EY input saves just one character edit; neither improves digit accuracy. Page levels and paper normalization help German Print (GP) on validation, but neither closes the gap. No basis here for automatic replacement.

All 60 corpus manifest rows screened: Der Bazar (34), Illustrirte Wäsche-Zeitung (26). `development/bazar-1898-154.jpg` and `development/bazar-1898-155.jpg` are visually blank; no reference or score. 38 development scans (81 lines, 3,536 characters, 34 digit-bearing lines); 20 validation scans (44 lines, 2,170 characters, 23 digit-bearing lines). Entries: normalized character edits / CER; exact digit-run sequences on digit-bearing lines.

| Reader and input | Development edits / CER | Digits | Validation edits / CER | Digits |
|---|---:|---:|---:|---:|
| GP enhanced A1 (usual) | 57 / 1.612% | 30/34 | 37 / 1.705% | 20/23 |
| GP page levels A2 | 59 / 1.669% | 30/34 | 30 / 1.382% | 20/23 |
| GP paper A3 | 55 / 1.555% | 30/34 | 32 / 1.475% | 21/23 |
| EY raw A0 (usual) | 21 / 0.594% | 32/34 | 13 / 0.599% | 21/23 |
| EY page levels A2 | 18 / 0.509% | 33/34 | 12 / 0.553% | 20/23 |
| EY paper A3 | 19 / 0.537% | 33/34 | 12 / 0.553% | 21/23 |
| Bonn Sep 2024 A2 | 133 / 3.761% | 29/34 | 92 / 4.240% | 14/23 |
| Bonn May 2025 A2 | 109 / 3.083% | 30/34 | 70 / 3.226% | 16/23 |

Validation only: among 16 normalized GP-A1 vs EY-A0 line disagreements, switching from EY to GP only if both A2 Bonn readings equal GP changes **0 lines** (13 edits, 36/44 exact, 21/23 digit-exact). Exploratory digit-only version: four digit disagreements, two switches, **20/23**. On 42.1 the three readers add an extra 1; on 57.0 they drop both 42s instead of misreading one. Matching digit runs alone cannot establish line correctness. Bonn checkpoints are related, not independent votes.

## Protocol and limits

`experiments/mixed/reference.txt` is a single visual transcription pass from original scan crops frozen before recognition, not corrected from predictions. `experiments/mixed/boxes.json` keys are one-based manifest row and zero-based candidate, with xyxy exclusive-end rectangles after clockwise rotation on row 9, counterclockwise on 39. The optional `sample` command proposes strips using adaptive threshold and horizontal dilation (manual boxes on 9, 24). Visually select readable lines or fragments, including prose, pattern instructions, measurements, captions, advertising and degraded material. Not random: favors legible lines, short labels and digits. Some skew, marginal ink from neighboring lines, punctuation and spacing uncertainty remain. No second annotator or training-overlap check. **Cannot measure omissions, blank-page hallucinations, segmentation, reading order or full-page CER.**

Full-page tones before cropping: OpenCV grayscale JPEG decode A0 (minor rounding differences possible vs PIL), production ImageMagick auto enhancement A1, ink experiment's parent levels A2 and unmasked Hybrid V3 normalization A3. Same rectangles on every arm; EY split points anchored on A1. Deployed MLX readers, FP32 EY and experimental FP32 Bonn adapter, common Rust decoder. No Core ML prediction (expected protobuf warnings). CER = sum of per-line Levenshtein distances / total reference length using `fraktur_ocr.review.normalize`. Digits = ordered lists of decimal digit runs, excluding fractions like ½, not checking units or decimal punctuation. One digit-free development line gained digits on GP-A1, none on other arms or validation.

## Reproduce from project root

Requires local `tmp/corpus60/manifest.tsv` and JPEGs, installed GP/EY models and built CTC decoder, ImageMagick 7, sibling Historical Pages native backend as in `experiments/ink/README.md`, both dated Bonn models per `experiments/flow/M4_RESEARCH.md`. Use a fresh `tmp/mixed/`. The sample script verifies manifest identities and source hashes. For these pinned local scans it raises the in-process PIL threshold for a 201 MP internal Sauvola tile.

```bash
(
 set -e
 source kraken-env.sh
 export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 MAGICK_THREAD_LIMIT=2
 # Optional: python3 -m experiments.mixed.sample sample 1 60
 python3 -m experiments.mixed.sample prepare 1 60
 python3 -m experiments.mixed.run
)
```

Outputs under `tmp/mixed/`: numbered crop folders, `predictions.json`, `summary.json`, `vote.json`. The initial run cached extra candidates too; the replay command writes only frozen rectangles. Four-line smoke test followed by 125 × 8 readings; verified all 125 A0 arrays pixel-for-pixel against direct scan slices.

### Integrated selective control

With the exported models available, run `python3 -m experiments.mixed.selective` after the main screen. This uses the actual optional conflict path (B0 per-line levels, not page A2). A hypothetical GP override requiring both Bonn readings to agree with GP on the whole normalized string changes 4/20 development disputes (21 edits unchanged) and 0/16 validation disputes (13 unchanged). Digit-only agreement would change just 57.0 on validation, still 21/23 correct. The production feature only records review evidence.
