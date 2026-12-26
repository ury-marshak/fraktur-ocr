# Optional Bonn conflict review

`--bonn DIR` adds **both** Chronicling Germany releases (2024-09-24, 2025-05-14) to normalized German Print / Eynollah disagreements only. Off by default. This never changes selected text, ALTO, the original pair, edits, conflict status or sorting signals. It cannot find common-mode errors. The checkpoints are related, not independent votes. No accuracy or automatic replacement claim.

## From the project root

Use the normal production environment, weights and Rust decoder. For the exporter supply the two original `DATE/ocr.mlmodel` files as in `experiments/flow/M4_RESEARCH.md`. Production needs only the converted Bonn files in addition to normal dependencies.

```bash
source kraken-env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 MAGICK_THREAD_LIMIT=2
python3 -m weights.export_bonn tmp/flow/cg -o tmp/bonn/models
python3 dual_ocr.py --bonn tmp/bonn/models --ctc-threads 2 -o tmp/bonn/pages examples/annoshow-plus.jpeg
python3 -m fraktur_ocr.batch --bonn tmp/bonn/models --ctc-threads 2 -o tmp/bonn/collection examples
```

The exporter checks source SHA-256 before Kraken loading and verifies FP32 tensor and codec round trips. Runtime checks the release, format, padding, dtype and pinned codec/tensor fingerprint; incompatible files fail, with no fallback. Core ML compilation warnings during Kraken loading are expected; inference here is MLX, not Core ML. Shared CNN/BiLSTM conversion, distinct codec sizes (182/186 including blank), width-sorted batches of four, height 120 Lanczos, horizontal padding 16, Rust beam 10. No monkeypatch or experimental module required.

For input diversity, use B0 line levels on the existing original gray crop, distinct from raw Eynollah and enhanced German Print. Stretch p1–p85 to 0–255 if span >20, else leave unchanged. This matches the frozen CPU comparison without a page-wide normalization pass or a new dependency. Not A2 page levels or A3 paper. Avoid the large September degradation on enhanced/strong-guidance inputs seen in `experiments/ink/README.md`.

`lines.json` v1 adds optional page `bonn` (selection, preprocessing, backend, decoder, release-keyed source and exported file hashes), `seconds.bonn`, and conflict-line `bonn[DATE]` (raw, normalized, CTC signal and alternatives). `review.html` shows these as review-only readings. Batch configuration hashes both extra files only when enabled; changing either or toggling the option invalidates receipts. As before, package code changes also invalidate previous runs.

## Local verification

Also requires frozen `tmp/binphase/raw/` and per-release `tmp/flow/cg/DATE/scores.json` from M4. Run serially:

```bash
python3 -m experiments.bonn.parity --limit 35
python3 -m experiments.bonn.smoke
python3 -m unittest tests.test_bonn tests.test_batch tests.test_alto tests.test_ocr_review tests.test_ctc_signals
```

- All 35 normalized conflicts among the 190 fixed references: exported MLX and freshly run Torch CPU FP32 matched raw strings **35/35 each**, and normalized strings matched saved levels readings. Maximum absolute valid-frame logit differences: September 0.000515, May 0.000610 (test bound 0.001). Same preprocessing and Rust search, independently loaded codecs. See `tmp/bonn/all.log`.
- Six frozen crops pasted into a synthetic page: six lines detected, five conflicts with both readings, one unannotated. Enabled batch and default single CLI gave identical original line records and byte-identical ALTO; both validated against the schema. Rerun skipped by receipt. See `tmp/bonn/smoke.log`. This checks integration, not natural page quality or throughput.
- 18 tests passed locally (`tmp/bonn/test-final.log`); production-weight and parity tests are conditional on local artifacts. Export repeated with matching canonical fingerprints.
