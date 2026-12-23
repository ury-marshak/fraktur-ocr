# Experiment C — fixed-crop recognition

`tmp/expC/comparison.html` shows the source images and raw readings. `metrics.tsv` contains per-set, per-page and held-out body/caption results. `reference_scores.tsv`, `pairs.tsv`, `votes.tsv` and `disagreements.tsv` are the line, paired, consensus and B3 review tables respectively. Scores are against provisional transcriptions, not corrected editions.

## Protocol

`freeze_recognition.py` takes 92 scored inputs from Experiment A (joined lines in manual regions) and recreates all 2,179 B3 crops from saved page masks. It asserts the box and region of each crop against the earlier JSON and records SHA-256 hashes. The first 190 rows of `manifest.json` are the 92 originals and 98 manually transcribed B3 lines from 24 sample blocks in 12 issues (1897–1919). Other B3 lines have **no reference**. All models receive the same enhanced grayscale inputs, not original color scans. `prior.json` is a reproducibility check, not ground truth. German Print reproduced every prior string.

CER and WER sum per-line Levenshtein distances over normalized characters and whitespace tokens. As in `benchmark_resolution.py`, collapse whitespace, fold ſ to s and ⸗ to -, map -- to — and remove spaces between a digit and ¼, ½ or ¾. The original denominator was 4,019 + 4,919 = 8,938 characters. After correcting Flossgarn to Flossingarn (1912_116), it is 8,940. Experiment B counted 74 additional inter-line spaces when joining its 98 lines into 24 blocks. Exact means identical after normalization. Punctuation, letters and numeric-token edits are independent projections, **not** an additive decomposition. Numeric tokens include runs of digits (including decimals), standalone Roman numerals and fractions. Long-s counts describe raw output only: the references do not preserve long s. No modernizing dictionary or language correction was used.

`votes.tsv` replaces the baseline only if at least three models produce the same normalized whole line. The oracle instead picks the best-scoring line using the reference; it is not an inference strategy. Both are exploratory, not independent validation. The comparison does not test segmentation or reading order.

## Local inference

Eynollah [archive](https://zenodo.org/records/21381102) `models_inference_ocr_v0_9_1.zip` (per-member CRC and archive MD5 verified), upstream source `qurator-spk/eynollah` at `541c7486a314b0a0ad973f66072abb812cf3b291`. No Eynollah-to-MLX conversion. Inference follows the relevant model code rather than running the full upstream page CLI.

- C0: German Print FP16 MLX, width sorted, batch 96. C1: Digitue Kraken PyTorch MPS, batch 48. Both use proportional Lanczos at 120 px and mean decoded character confidence. A separate Digitue MLX check differed from native on 7 unscored lines and none of the references.
- C2/C3: TensorFlow 2.22.1 CPU. Each input is replicated to RGB; the binary companion is **crop-level Otsu** rather than Eynollah's page binarizer. Resize nearest-neighbor to height 32, cap/pad to width 512, use upstream long-line splitting. Batches of approximately 64 are dispatched as eight concurrent chunks of up to eight. C3 is the general September **30** SavedModel, not the September 4 model in the published table. C2 is the degraded August 5 training graph: `expc_nhwc.py` wraps the unsupported channels-first convolution in transposes in a local copy, retaining its weights. The training head passes softmax through unchanged; as in upstream `cnn_rnn_ocr_model4inference`, average image/binary softmax and use TensorFlow CTC beam width 10 and the supplied vocabulary. C3 includes its own decoder. Raw CNN scores use exp(−log probability / steps), so **smaller** is better. The report uses their reciprocals after averaging split-piece scores.
- C4: PyTorch 2.14.0 MPS FP32, Transformers 5.4.0, batch 32, upstream split and four beams. Explicitly restore the archive’s generation settings that Transformers 5 otherwise drops (192 tokens, early stopping, length penalty 2, no repeated trigrams); enable decoder caching. Confidence is exponentiated beam score, clipped at 1. Confidence scales are not calibrated across models.

## Repeat with the installed project-local dependencies and A/B artifacts

```sh
source kraken-env.sh
# python3 fetch_ocr.py  # only to recover models; requires tmp/line-search/zen.json
python3 freeze_recognition.py
python3 expc_kraken.py C0
python3 expc_kraken.py C1
for model in C2 C3; do
  TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=12 python3 expc_cnn.py "$model"
done
HF_HUB_OFFLINE=1 python3 expc_trocr.py
python3 recognition_report.py
```

Runtime packages for the CNNs and TrOCR are under `tmp/expC/{cnn,trocr}/deps`. Timings are single-run throughput observations, not an isolated hardware benchmark. MLX/Kraken exclude file reads and warm up on 12 lines; CNN wall time less load and TrOCR stage times include file reads and first inference. C2 overlapped C4. Peak process RSS does not capture all Apple GPU allocations. See `tmp/expC/C{0,1}_metrics.json`, `tmp/expC/cnn/C{2,3}.timing.json` and `tmp/expC/trocr/timing.json`.
