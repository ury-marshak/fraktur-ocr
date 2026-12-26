# M5 · Mixed-source physical recovery validation

**Keep existing line geometry and L3 defaults.** Broad second look is useful as a small editorial queue, not automatic admission. Folio can propose missing labels or alternate crops; do not replace original boxes, delete the remainder of a line, or change removal permissions. No new production inference or article hierarchy.

| Frozen comparison | Development (40) | Validation (20) |
|---|---:|---:|
| Dual OCR rows | 7,864 | 4,361 |
| L3 admitted | 7,392 | 4,235 |
| Broad candidates / faithful | 17 / 6 | 6 / 0 |
| Narrow candidates / faithful (subset) | 6 / 3 | 2 / 0 |
| Original detector sampled anchor coverage | 80/81 | 44/44 |
| With Folio | 80/81 | 44/44 |
| Inspected Folio extras / new print boxes | 96 / 12 | 58 / 2 |
| Folio cuts losing same-line print | 29/33 | 8/10 |
| Recrop edits on scored non-ad lines | 22 → 98 (13) | 18 → 125 (6) |

All 60 scans were processed, including two blank development pages. These are **not** page-level accuracy metrics: geometry coverage on the prior 125 anchors is not recognition or translation coverage. The 61 disputed February lines and the three favorable recrops on scan 13 were development examples, not independent evidence for changing defaults. The mixed recrop comparison uses paired unmasked rectangles rather than replaying the masked production crop. Inspecting lost content on the scan is the decisive test. The two new validation labels are Fig. 116 and Fig. 125 on manifest row 51; none of the 20 wide extras on validation contained new print. No ordinary body lines were found among inspected Folio extras; neither method can see material missed by both detectors.

## Reproduce

From root with `kraken-env.sh` sourced, the original `tmp/corpus60/manifest.tsv` and scans, existing weights and CTC decoder, and isolated Folio dependencies from `experiments/folio/README.md`:

```bash
mkdir -p tmp/physical
for split in development validation; do
  python3 -m fraktur_ocr.batch tmp/corpus60/$split -o tmp/physical/$split
done
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=tmp/folio/model:../historical-pages/.venv/lib/python3.12/site-packages tmp/folio/env/bin/python -Bsu experiments/physical/folio.py
```

Use fresh output paths for a fresh experiment. Follow [admission](admission.md), [gaps](gaps.md) and [recrop](recrop.md) for the individual screens, assumptions and review evidence. Use manifest index, not processing sequence. Run development and freeze sampling and rules before examining validation. Decision model calls were one-time development costs; there is no new service dependency in the production OCR path.

Next test: orientation and page-edge rescue on ordinary scans, with original and candidate text side by side. Keep short figure labels in scope. Keep translation request size separate from physical paragraph boundaries: evaluate page-sized or larger inputs with persistent line identifiers and a glossary when translation starts.
