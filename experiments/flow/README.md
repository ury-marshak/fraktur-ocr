# Reading order pilot · February 1913

Run from the Fraktur project root. Local only, no changes to the parent or production pipelines. Keep the February Phase M outputs fixed.

```bash
P=$HOME/work/historical-pages
(
  export PYTHONPATH="$P/.venv/lib/python3.12/site-packages" HF_HUB_OFFLINE=1
  # Parent venv has a dangling Homebrew Python symlink; use local uv CPython 3.12.
  py=$HOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3
  mkdir -p tmp/flow
  "$py" -Bs "$P/.venv/share/pp-doclayoutv3/run.py" --threshold .35 tmp/phase-m/page*/scan.jpg >tmp/flow/pp.json
  "$py" -Bs experiments/flow/heron.py "$P" >tmp/flow/heron.json
)
(
  source kraken-env.sh
  python3 -m experiments.flow.compare >tmp/flow/comparison.txt
  python3 -m experiments.flow.fetch_order  # ~100 MB, pinned ZIP range, size and CRC checked
  python3 -m experiments.flow.order >tmp/flow/order.log
)
```

`tmp/flow/index.html` compares PP-DocLayoutV3 polygons with Docling Heron rectangles. PP numbering is sorted reading rank, Heron has **no order prediction**. Thresholds .35 PP / .40 Heron. Whole leveled page, single pass. Red=picture/image/table. Blue=everything else, including titles and captions. Match the center of each L3 line to its highest-scoring blue region. This proxy is neither true text recall nor a check of correct paragraph membership. The sample is selected, not a representative test set.

| Existing L3 line centers inside text-like regions | PP | Heron |
|---|---:|---:|
| All 11 scans | 1198/1794 | 1063/1794 |
| Excluding the two oversized pattern sheets | 1156/1260 | 1061/1260 |
| Pattern sheets 19 and 20 | 42/534 | 2/534 |
| Scan 10 | 115/167 | 106/167 |

Of 29 Phase M cross-unit continuations, PP covered both ends in 18: eight in the same detection, six in successive detections and four in the right direction but separated. Heron covered both in 17, four together. On 10 PP orders 52→53 consecutively but neither detector covers both 129 and 130. On 09 PP orders 17→33 correctly but not consecutively. Do not use either detector to exclude OCR lines. Try local crops/overlapping bands before drawing conclusions about tiny text.

## Earlier evidence

The Nov 19 Pi CLI session for the former `~/work/enhance-pulp-pages-curves` records the parent project's artwork—not reading order—benchmarks. Several referenced converted run folders were not present at review time. On 13 pulp scans using 16 artwork probes: Heron 14/16, Surya Fast Layout 9/16, YOLOv8s 7/16 (640), DocLayout-YOLO 6/16 at ≥80% artwork coverage. Corresponding mean prose overlap 36.7%, 7.1%, 28.4%, 0.1%. Other runs tested Heron-101, PP-DocLayoutV3, Historic Newspaper Illustrations YOLO11n, YOLOE-26n, Qwen3.5-0.8B/4B and Gemma 4 E2B/E4B. Different samples, not a single ranking.

See also `tmp/H/summary.html`, `experiments/segmentation/h0.py` and `experiments/segmentation/h_summary.py`: previous Fraktur study of Eynollah B3, Heron, historic YOLO, YOLOv8s, DocLayout-YOLO DocStructBench and DocLayNet over 40 development scans. Heron full-sheet found all 148 illustration patches but overlapped 34.4% of sampled text area. The historic newspaper model's best mean illustration coverage was 58.8%. Two Heron bands covered 18/21 known missed locations versus 11/21 for full page. These do not measure semantic reading order.

## Online sources and next candidates

- [Eynollah order model](https://github.com/qurator-spk/eynollah/blob/main/docs/models.md#6-reading-order-detection) and [CLI](https://github.com/qurator-spk/eynollah#reading-order-detection). Compare `machine-based-reading-order` with the full heuristic baseline on PAGE XML. Our existing production path uses only the region and line networks, not this model. Release [Zenodo 21381102](https://zenodo.org/records/21381102) includes `model_eynollah_reading_order_20250824.onnx`.
- [Folio Newspaper Line Detector](https://huggingface.co/foliokestrel/folio-newspaper-line-detector) was trained on 132 Austrian newspaper pages. Useful independent line/gap detector, not an article order model. [19c Newspaper Column YOLO](https://huggingface.co/ambrosfitz/19c-newspaper-column-yolo) is trained on 19th-century American papers; test gutter support rather than expecting correct flow around garments.
- [Historic Newspaper Illustrations](https://huggingface.co/small-models-for-glam/historic-newspaper-illustrations-yolov11) and [Europeana detector](https://huggingface.co/davanstrien/europeana-newspaper-detector-v1) target art, not word order. [American Stories](https://github.com/dell-research-harvard/AmericanStories) is a useful design precedent for associating disconnected boxes, not a German turnkey model. [LayoutReader](https://huggingface.co/hantian/layoutreader) is a generic box-order baseline; check noncommercial license.

A proper follow-up needs independently marked next-region links, negative examples, article IDs and held-out issues. Report direction separately from immediate adjacency, cross-caption continuation, competing candidates and abstentions. Compare combined geometry/language signals against each component with exactly the same OCR inputs.

### Eynollah order-only probe

`tmp/flow/order.json` and `tmp/flow/order.log`: feed the 672×448 three-channel ONNX network using unions of line boxes per L3 unit (first and last channels /3) and a page mask of all admitted lines (middle channel /5). Score each of the 29 M pairs in both directions at 0.5. This intentionally simplified input omits image, separator and header channels of the complete upstream PAGE pipeline. 27 agree in both directions; two oppose, none inconsistent. **Not 93% accuracy**: these were preselected forward pairs, no distractors or ground truth. A method always following the original line IDs agrees on 29/29, by construction. Direction alone does not establish adjacency. Inspect 03:80→84 (plausible German continuation across a column reset) and 20:133→134 (suspicious return from `Stoff, 80 cm breit` to an isolated `(Abb. 114.)` far above). Keep evidence advisory.
