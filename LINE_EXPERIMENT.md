# Experiment A: line segmentation inside fixed regions

Run in the project root, after the page06, geometry and reference preparation steps. Reuse the local Kraken environment and existing German Print weights. This is a benchmark, not a change to the page OCR defaults.

```sh
source kraken-env.sh
mkdir -p tmp/line-search/cislib
for file in morph sl toplevel; do
  curl -fsSL "https://raw.githubusercontent.com/cisocrgroup/ocrd_cis/a30ce3b033deddb70e7f18a479b2e5dc02bd4f26/ocrd_cis/ocropy/ocrolib/$file.py" -o "tmp/line-search/cislib/$file.py"
done
python3 fetch_textline.py
python3 benchmark_lines.py
python3 line_report.py
```

`fetch_textline.py` uses byte ranges from [Zenodo record 21381102](https://zenodo.org/records/21381102) and verifies the ZIP entry size and CRC. Extracted ONNX SHA-256: `bc6575898c41bba852b3c5367c92add6663ba121e45c325fe770e1cc05241e5c`. OpenCV DNN 5.1 runs it; no TensorFlow or separate ONNX Runtime needed. Individual arms can be rerun by passing their names to `benchmark_lines.py`. `tmp/lines/comparison.html` uses relative links to the generated crops; keep the subdirectories alongside it.

## What is being compared

All runs use the same enhanced grayscale inputs, hand-marked regions, line recognizer (MLX German Print FP16, width-sorted batch 96, proportional Lanczos to height 120) and normalized references from `benchmark_resolution.py`. Page 06 has 32 body and 20 caption samples, the two ANNO pages have 20 samples each. There is no full-page transcription ground truth.

- `projection`: previous density peaks and valley cuts; deskew only zones at least 180 px tall.
- `deskew`: same but minimum height 60 px. All remaining arms also use 60 px unless falling back.
- `ocropus`: Kraken `pageseg` scale, gradients, seeds, propagation and filtering per zone. No column detector. Mask unrelated ink and pad two pixels.
- `ccomps`: projection seeds plus OCR-D CIS `propagate_labels_majority` on 4-connected ink. Expand the original rectangle as needed and mask foreign ink. This tests the assignment step, not the entire OCR-D processor or its polygon construction.
- `eynollah`: standalone Eynollah textline network at 2000 px page width, overlapping 672 px tiles with Hann blending, artificial boundary threshold 0.1, skeleton and 3×3 dilation. Within each zone, split by connected components, filter small fragments, spread labels up to 6 px to collect ink. Custom extraction, not the upstream full layout pipeline. Its scores include the effects of fragmentation and this postprocessing.
- `joined`: follow-up on Eynollah fragments. Merge components within a zone when their vertical overlap is at least 60% of the taller height and their horizontal overlap is at most 10% of the narrower width. No reference text or baseline boxes used.
- `guarded`: follow-up after seeing a dropped caption. Use `ccomps` only if every line in the zone can be paired one-to-one with the original projection. Otherwise keep that zone's original crops. This protects coverage relative to the baseline, not against errors shared with it. It also prevents adding genuinely missed lines.

Each page's `results.json` includes all detections, matched rows and sample scores. Match by minimum-cost assignment within the same region, requiring horizontal overlap of at least 25% of the wider box and center displacement below 65% of baseline height. Text is not used for matching. An unmatched reference contributes its full normalized length as deletions. Extra detections are reported separately and are not included in sampled CER. A split line may thus incur many deletions even if its text survives in other fragments. Matched counts are agreement with baseline geometry, not line recall. Timings are single runs, exclude OCR, and exclude shared baseline preparation for the guarded arm.
