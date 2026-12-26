# Bonn 2025 layout and baseline pilot · frozen February geometry

**Keep as corroboration, not an automatic gap filler or separator veto.** Ran both released state dicts locally against `tmp/phase-m/pageNN/{scan.jpg,reading.json}`. No recognizer, reading-order prediction, edits or page uploads. The four selected hard pages are not held out; agreement with existing boxes isn't recall, precision or accuracy.

| Scan | Text centers / rows | Text area | Baseline support | V/H long components | Outside runs → also text |
|---|---:|---:|---:|---:|---:|
|09|176/176|21%|176|3/2|3 → 1|
|10|167/167|22%|167|2/4|6 → 3|
|19|248/248|41%|248|133/175|706 → 527|
|21|51/51|36%|50|24/45|454 → 274|

* Text = center argmax caption, paragraph, heading, header or inverted (1,3,4,5,9). All 642 centers, including both ends of all 11 cross-unit seams. On 10 PP/Heron covered 115/106 of 167 in `experiments/flow/README.md`; here even 129→130 is supported. Different resolution, tiling and pixel vs polygon tests. Only **one** center labeled caption across these scans; 119 headings on 19 alone. Don't infer roles from coverage.
* Baseline = ≥half of box width with a vertical local maximum (5 rows, ties kept) inside the box at ≥.5 baseline minus endpoint probability on the half-resolution map. 641/642; exception 21 row 455 (`42`). Not one-to-one matching. Outside runs: remove frozen boxes plus ~10 px margin, dilate 3×3, 8-connected components ≥100 original px wide, width ≥5× height. Also text = midpoint 12 px above component center text-like. Inspected **all nine** raw extras on 09/10 (garment detail, no evident omitted line), and ten widest joint hits each on 19/21 (rules, pattern marks and grids, no convincing new prose). Not an exhaustive audit. A useful next test is scoring existing disputed geometry against typical artwork negatives, excluding grid sheets, not adding these runs.
* Separators: argmax 6 vertical / 7 horizontal components ≥120 px long and ≥5:1. Scan 10 has a credible bottom rule at y≈3435, but also garment strokes; 21 has masthead rules and many grid edges. A naive straight center-to-center test against **any** separator pixel hits 2/11 frozen cross-unit links, both on 10 (52→53 vertical, 129→130 horizontal). Neither crossing disproves continuity. 09 17→33 has no crossing, which doesn't establish adjacency.

## Reproduce from project root

Use fresh scratch (inference skips existing PNGs). Python 3.13.11, CPU FP32, one 1024² tile at a time, two Torch threads, interop one. Local run used isolated venv copies of installed packages at these versions. ~96 s inference total; sampled RSS up to ~9 GiB, run serially. SHA256 pins for source and weights in `run.py` record observed bytes, not publisher signatures. Only the pinned architecture module executes, minus unused helper import; no upstream loader, downloads of pretrained backbones or unrestricted unpickle. [Model directory](https://gitlab.uni-bonn.de/digital-history/Chronicling-Germany-Dataset/-/tree/main/models) · [upstream inference source](https://github.com/Digital-History-Bonn/Chronicling-Germany-Code/tree/883ca61a8f65da0ddcd1a54489bb087bdab20a6c/src/cgprocess). No paper-run identity assumed.

```bash
set -e
t=tmp/bonn_layout
mkdir -p "$t"
uv venv --python 3.13 "$t/env"
py=$t/env/bin/python
uv pip install --python "$py" torch==2.14.0 torchvision==0.29.2 numpy==2.4.6 scipy==1.16.3 pillow==13.0.0
for f in layout_2025-05-14.pt baseline_2025-05-19.pt; do
  curl -fsSL "https://gitlab.uni-bonn.de/digital-history/Chronicling-Germany-Dataset/-/raw/main/models/$f" -o "$t/$f"
done
p=src/cgprocess/layout_segmentation/models/dh_segment.py
mkdir -p "$t/Chronicling-Germany-Code-master/$(dirname "$p")"
curl -fsSL "https://raw.githubusercontent.com/Digital-History-Bonn/Chronicling-Germany-Code/883ca61a8f65da0ddcd1a54489bb087bdab20a6c/$p" -o "$t/Chronicling-Germany-Code-master/$p"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
"$py" -IB experiments/bonn_layout/run.py > "$t/run.log"
"$py" -IB experiments/bonn_layout/compare.py > "$t/results"
```

Grayscale replicated in three channels, [0,1], original scale dhSegment (float normalization buffers preserve checkpoint means/stds), half-size bilinear BasicUNet (functional MONAI-default implementation, all parameter keys consumed). Both use black padding, 768 core + 128 halo each side. Independent unmasked baseline evidence, not upstream full-page instance statistics, layout masking, XML or polygon extraction; no numerical parity claim. `tmp/bonn_layout/NN.json` contains row scores, seam crossings and candidate boxes; `NN-{layout,base}.png` raw class IDs / clipped difference ×255, `NN-sep.jpg` red vertical, blue horizontal; `NN-{gaps,joint}.jpg` review strips.
