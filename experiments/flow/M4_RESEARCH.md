# M4 research · historical layout, flow and Bonn OCR

**Decision:** keep Eynollah and German Print. Validate a selective extra vote using the September 2024 Bonn checkpoint; don't use it to overwrite readings yet. Benchmark reading order independently of OCR. The Bonn dataset is particularly relevant to our layout problem, but its reading order was assigned automatically, not manually corrected.

## Models and evidence

- [Chronicling Germany, published paper](https://data.mlr.press/assets/pdf/v02-16.pdf), Tables 1, 4–7 and §3; [dataset](https://gitlab.uni-bonn.de/digital-history/Chronicling-Germany-Dataset), [code](https://github.com/Digital-History-Bonn/Chronicling-Germany-Code). 801 pages (1617–1933), including 11 pages of Der Bazar (1856) and eight of Mode und Haus, Illustrirte Kinderwelt (1889). 561/801 are Kölnische Zeitung. Layout labels include captions, paragraph, headings, horizontal and vertical separators. Combined pixel F1: paragraph .97, caption .63, image .70. Try layout_2025-05-14.pt for separators and semantic cues, baseline_2025-05-19.pt for independent omitted-line evidence. Not tested locally here. OCR LSTM published distance .022 per character with ground-truth upstream inputs vs .070 for full pipeline; neither is directly comparable to the fixed-line test below. Table 6's Mannheim newspaper baseline should not be equated to our German Print model. Source snapshots: `tmp/flow/m4-cgpress.md`, `tmp/flow/m4-cgfolder.md`, `tmp/flow/m4-cgpredict.md`.
- [Orli](https://github.com/mittagessen/orli), [Apache-2.0 checkpoint](https://zenodo.org/records/20558179), [paper](https://arxiv.org/abs/2606.04166). Highest-priority new independent comparison: detects baselines already ordered, using a visual encoder and autoregressive decoder. ~200k training pages including German, 594 MB, high resolution 1920×1440. Requires bfloat16 per upstream; test device compatibility first. No semantic block boundaries. Compare line coverage separately and score order only on matched lines. `tmp/flow/m4-orlimodel.md`, `tmp/flow/m4-orli.md`, `tmp/flow/m4-orlipaper.md`.
- [Kraken reading order](https://kraken.re/7.1/user_guide/training_reading_order.html) can train geometry/class-only line and region order from PAGE/ALTO. A lightweight option if we obtain independent labels, not a semantic linker. [LIAS](https://github.com/WenjunSUN1997/seperator_ar_sep) uses separator evidence for article separation; relevant to ruled columns, less obvious for garment wraparound. [Finlam La Liberté paper](https://arxiv.org/abs/2607.15082) compares modular YOLO + LayoutReader + grouping against hierarchical extraction; [dataset](https://huggingface.co/datasets/Teklia/Newspapers-finlam-La-Liberte) and [evaluation](https://gitlab.teklia.com/adr/newspaper/evaluation). [Institutional Newspapers](https://github.com/institutional/institutional-newspapers-pipeline) uses a single-class detector with HDBSCAN column ordering; not a learned successor model. See `tmp/flow/m4-kraken.md`, `tmp/flow/m4-lias.md`, `tmp/flow/m4-hier.md`, `tmp/flow/m4-inpipe.md`.
- [Berlin article coherence dataset](https://zenodo.org/records/20265989), documentation `tmp/flow/m4-sbbdoc.md`: 167 triples, 501 pages, article annotations, Eynollah and PERO outputs. Important nuance: annotators started from Eynollah segmentation and order. Evaluate article cohesion and cross-page linkage here, not independent line order. [Austrian Newspapers](https://github.com/UB-Mannheim/AustrianNewspapers) gives external German-language OCR material; check training overlap before treating it as unseen.

## Recognition pilot

The [released models](https://gitlab.uni-bonn.de/digital-history/Chronicling-Germany-Dataset/-/tree/main/models) are individually downloadable. The checkpoint-to-paper-run mapping is not assumed. Run from the repository root with Phase C artifacts and the Phase L/M pilot available:

```bash
(
set -e
source kraken-env.sh
base=https://gitlab.uni-bonn.de/digital-history/Chronicling-Germany-Dataset/-/raw/main/models
mkdir -p tmp/flow/cg
curl -fsSL "$base/ocr_2024-06-02.mlmodel" -o tmp/flow/cg/ocr.mlmodel
python3 -m experiments.flow.cg_ocr
python3 -m experiments.flow.cg_check
python3 -m experiments.flow.cg_native
for d in 2024-09-24 2025-05-14; do
  mkdir -p tmp/flow/cg/$d
  curl -fsSL "$base/ocr_$d.mlmodel" -o tmp/flow/cg/$d/ocr.mlmodel
  python3 -m experiments.flow.cg_release "$d"
  python3 -m experiments.flow.cg_disputes "$d"
done
python3 -m experiments.flow.cg_summary
)
```

Local CPU FP32 Torch for Bonn, 120px proportional Lanczos, common Rust beam-10 CTC; not Core ML prediction (Kraken's protobuf causes a Core ML compilation warning). German Print and Eynollah rerun via deployed MLX paths on their usual enhanced and raw inputs. Same 190 lines, normalized using `fraktur_ocr.review.normalize`, 8,940 characters. No full-page inference, no training. Grayscale levels here are **per-line** clipping at 1st and 85th percentiles if range exceeds 20, not the display enhancement. Early June model failed on our crops; padding did not rescue it; native Kraken baseline transform and greedy decoding on raw/levels gave 1760/745 edits. The September model is especially sensitive to enhancement. Local outputs: `tmp/flow/cg/summary.json`, per-version `scores.json` and `disputes.json`, June `variants.json`.

| Model | Enhanced edits | Raw edits | Levels edits | Exact at levels | Numeric token edits at levels |
|---|---:|---:|---:|---:|---:|
| June 2024 | 2214 | 1720 | 731 | 66 | 61 |
| September 2024 | 3127 | 212 | 195 | 110 | 26 |
| May 2025 | 189 | 202 | 134 | 126 | 21 |

German Print 38 edits, 163 exact, 7 numeric edits; Eynollah 34, 162, 2. If a levels-adjusted Bonn line exactly matches German Print after normalization choose German Print, otherwise Eynollah. September: 25 edits, 9 lines improved and none worse; May: 27 edits, 9 improved and 1 worse. Both still have 2 numeric token edits. Models and variants selected after inspection, not independent validation.

Separate stress test: replay saved masks with component and box checks for 61 scan-reviewed February lines on which German Print and Eynollah disagree on digit sequences. Exclude eight symbol cases and six unresolved lines. Compare ordered digit runs only, not correctness of units, decimals or the entire string. Against the provisional Phase M review: German Print 23, Eynollah 33, September 28, May 25 exact sequences. Switching from Eynollah to German Print when September agrees with German Print gets 42 (12 fixed, 3 spoiled, 1 wrong to wrong); May gets 39 (13 fixed, 7 spoiled). Requiring both Bonn models to support German Print also gets 42 with 11 changes, 10 fixes and one spoil. Checkpoints are related, not independent votes. Use for review, not silent replacement. Validate on untouched issues, independent transcriptions and naturally occurring disagreements, including common-mode errors.

## M4 design

Freeze a fresh sample from other issues, including cross-page runs. Manually record next-text-unit, same-article membership, continuation of a split word, caption/figure relation, and explicit stops before seeing predictions. Include plausible wrong neighbors and true discontinuities. Use the existing OCR on all geometry-only arms. Compare current heuristics, upstream Eynollah with full context, PP-DocLayoutV3 and word-context reranking. Score Orli separately for detection and matched-order quality. Report immediate successor accuracy, article contamination, cross-caption and cross-page continuation recall, decision coverage and protected-art losses, stratified by document type. Pair direction on 29 preselected joins alone is not a useful win condition.
