# N4 · Binding and edge recovery

**Keep stored readings.** A local stretch is worth trying by hand on visibly compressed printing, not on all high-conflict margins. Do not infer hidden print or relax L3. This pilot does not estimate the merit of a full page-dewarping model.

From the repository root, with the M5 corpus, production OCR, L3 flags, MLX Eynollah weights and Rust CTC decoder:

```bash
(source kraken-env.sh && python3 -m experiments.curve.screen && python3 -m experiments.curve.pilot)
open tmp/curve/index.html
```

## Scope

`screen.tsv` in `tmp/curve/` records all 12,225 detections. For the 34 prose, wrap, fashion and technical pages, call a box marginal if either end is within 5% of the stored scan width from a side. This is not a physical gutter detector: whitespace varies, long lines can touch a margin while failing elsewhere, and completely missed lines are invisible here.

| M5 split | Zone | Detections | GP/EY conflicts | L3 held |
|---|---|---:|---:|---:|
| Development | Edge | 732 | 116 | 14 |
| Development | Interior | 4,120 | 697 | 142 |
| Validation | Edge | 374 | 93 | 3 |
| Validation | Interior | 2,222 | 298 | 30 |

The conflict excess is not consistent between splits. Of 209 marginal conflicts, 72 are on just two sides: 28 right (47/64) and 57 left (25/28). Native inspection shows compressed, disappearing type by the fold on 28, glare on 57, and comparatively flat text in sampled strips of 12 and 52. Conflicts and holds are not error counts.

## Targeted pilot

Selected the two conspicuous cases above after screening, so neither is an independent validation. `refs.tsv` is a single visual reading of **visible prefixes**, not full transcriptions. Some prior OCR was already known. Excluded uncertain 57-35. Compare the stored Eynollah reading with fresh FP32 Eynollah on unmasked native bands manually positioned across the column, with linear slope correction. The 28 strip covers lines 86–112 and stops before the deepest curl. The 57 strips cover lines 30–38 and 40–50. Stretch expands the outer 90 px progressively by 45 px in total. Contrast uses smoothed local extrema before sampling. No predictions guide the band coordinates. No model voting, translation or automatic edits.

For each reference use minimum Levenshtein distance to a prefix of the normalized prediction (including empty prefix). The rest of the prediction is **unscored**. In particular, spurious trailing digits on 28-106 and 28-112 do not hurt this metric. Dash spacing alone costs two edits on 28-94. Compare stretch to band to isolate geometry, not to stored alone: stored also differs in masking, extent and trimming.

| Treatment | 28 · edits / exact of 27 | 57 · edits / exact of 19 |
|---|---:|---:|
| Stored | 9 / 23 | 5 / 16 |
| Manual band | 4 / 24 | 11 / 10 |
| Stretch | 2 / 26 | 26 / 5 |
| Local contrast | 9 / 22 | 12 / 11 |
| Both | 8 / 20 | 28 / 4 |

28-110: the wider band alone restores the visible `133`; stretch also restores its stop. Do not attribute that number to stretching. 57-31: stretch changes `Randbordüre` to `Mandbordüre`. On 57 the stretch worsens 12 of 19 prefixes relative to stored and improves none. Repeat runs produced identical `readings.json`. Use `tmp/curve/index.html` to see the actual pixels and full outputs. Keep these as review examples, not replacements or evidence that a whole missing instruction can be reconstructed.
