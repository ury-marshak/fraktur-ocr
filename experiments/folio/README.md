# Folio · February 1913 geometry screen

**Use only as a second opinion for omissions within known prose areas.** The [original model card](https://huggingface.co/foliokestrel/folio-newspaper-line-detector) describes a CPU horizontal newspaper line detector, not order or semantic layout. Its Austrian evaluation is not a benchmark here. Used upstream `detect_lines.py` and `geometry.py`, ONNX CPU default width 1536 (height capped 4096), cutoff .6, whole grayscale page, one at a time. No OCR, training or changes to admissions.

A = Phase M `reading.json` rows (admitted, not exhaustive); B = Folio on corresponding `scan.jpg`, original half-open xyxy. Match = maximum number of one-to-one pairs at rectangle IoU ≥ .50. Separately link any pair overlapping ≥ half the narrower width with vertical centers within .4 times the taller height; count zero and multiple neighbors on each side. These loose links expose possible fragmentation/joins, including accidental and many-to-many overlaps. Not additive with Match. Neither side is truth.

|Page|A|B|Match|A unlinked|B unlinked|A→multiple B|B→multiple A|
|---|---:|---:|---:|---:|---:|---:|---:|
|01|38|71|38|0|33|0|0|
|02|7|110|6|0|99|2|0|
|03|171|222|155|0|43|10|7|
|09|176|205|171|0|28|4|3|
|10|167|224|159|0|44|11|3|
|13|271|502|267|0|231|1|1|
|17|229|246|224|0|10|8|4|
|19|248|92|0|232|78|8|8|
|20|286|78|1|262|60|3|11|
|21|51|1005|47|1|947|6|0|
|23|150|227|147|0|62|12|0|
|Total|1794|2982|1215|495|1635|65|37|

- Outside sheets 19/20, 1214/1260 (96.3%) A match. On 09/10 no A unlinked, no unlinked B even 5:1 wide. But 09 A34 splits into two boxes (4 px gap); B90 spans A20 and A22. On 10 A105 a tiny terminal fragment splits off; B189 covers A150 and A151. Don't transfer breaks automatically.
- **Real gaps relative to admitted rows:** screening B-only width/height ≥5 gives 71 crops. On 13 B309 and B317 sit between A159/161 and A161/166; B352 follows A191. All show continuous German print absent at those positions. On 17 B151 shows “Mme. H. L.” above A165. Check against upstream exclusions before reinstating; absence here doesn't identify which stage lost or deliberately suppressed a row.
- 21 alone contributes 55 wide candidates: B2 is the Handarbeiten-Beilage heading, the other 54 look like stitch grids. Width alone fails. Mask chart/illustration regions and require neighboring prose support before human review. On 19 even A0–3 visible printed labels are missed; only 1/534 matches across both oversized sheets. No tiled or alternative-scale test; do not extrapolate to native-resolution crops. Did not run the optional column model.

## Reproduce from project root

```bash
D=tmp/folio; mkdir -p "$D/model"
rev=1ec908e68efe01e958dd2244efc5484a1088fcd9
for f in model.onnx requirements.txt geometry.py detect_lines.py config.json; do
  curl -fsSL "https://huggingface.co/foliokestrel/folio-newspaper-line-detector/resolve/$rev/$f" -o "$D/model/$f" || exit 1
done
uv venv --python 3.12 "$D/env"
uv pip install --python "$D/env/bin/python" numpy==2.5.5 scipy==1.18.1 Pillow==13.0.0 onnxruntime==1.22.1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$D/model" "$D/env/bin/python" -Bs experiments/folio/screen.py
```

Actual pilot used isolated uv Python 3.12.12 with ONNX Runtime 1.22.1 and the other three versions above via read-only `PYTHONPATH=tmp/folio/model:../historical-pages/.venv/lib/python3.12/site-packages` after a shared download lock timeout. Model SHA256 `0a4702e443ba898a58001b1c8fa928ac7e26c4cc0548bca79916a528d2a79d07`. Two runs gave identical count tables. `tmp/folio/pageNN-links.json` indexes B by zero-based array position, A by original row ID. `tmp/folio/audit.jpg`: first ten per category B-only, A-only, split A, joined B for 09/10/19/21; `tmp/folio/wide.jpg`: wide B-only crops (sheet capacity 80). Selected scans only, no precision or recall estimate.

## Trace omissions through admission

`python3 -m experiments.folio.trace_gaps` checks the 71 wide B-only boxes using the same loose overlap but **all** raw detections. `tmp/folio/trace-gaps.json` records 53 with held detections and 18 without. All four prose/name examples above were already in raw OCR: 13 B309→160, B317→164, B352→196; 17 B151→164. Each was flagged weak OCR and uncertain context; two had disputed digits. Review these rather than inserting a duplicate. The 21 B2 masthead has no raw overlap. Importantly, 44 wide boxes on 21 also match held detections: independent agreement alone would reinstate chart noise.
