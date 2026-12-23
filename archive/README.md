# Historical OCR experiments

These files are kept for reference, not imported by the current pipeline. They use the flat imports, filenames and cache paths of the original research tree. To reproduce a benchmark, use a separate checkout of commit `b641087` and supply the corresponding local models and intermediate results. Moving a script back on its own may not be sufficient.

- `experiments/`: preprocessing, Kraken and MLX trials, geometry, segmentation, alternative recognizers, reports and profiling.
- `references/`: manually checked line samples, not complete page transcriptions.
- `scans/`: earlier example images. The two ANNO examples remain in `../examples/`.

The historical instructions below refer to that checkout, not to the current runtime.

In the original M4 Pro comparison **with the C++ decoder**, one 205-line July 1912 page took 104.03 s with TensorFlow, 16.70 s with MLX FP32 and 16.95 s with MLX FP16 including startup. Eynollah alone took 53.476, 0.884 and 0.573 s respectively. FP32 reproduced every line; FP16 differed on one period in line 158. All three flagged the same 33 lines. These single-page results are not guarantees of parity on other scans.

For a warmed recognition-only comparison, run `python3 benchmark_eynollah.py --tensorflow` in the sourced environment. This requires the local Phase C paired crops, manifest and predictions. Timings include preprocessing and decoding, but exclude page layout, file reads and model loading. See `tmp/port/*.json` for the individual runs. `python3 -m unittest test_mlx_eynollah test_ocr_review` also checks the decoder and, when available, page results under `tmp/port/{tensorflow,mlx-fp32,mlx}/1912-07_page09/`.

With Rust built and the 64-piece benchmark results available, run `python3 benchmark_ctc.py`. It replays the same probability tensors for every thread configuration and checks exact text before timing full recognition. Results: `tmp/port/ctc-benchmark.json`. On the 190-line sample (210 pieces), the eight-thread Rust decoder reduced median FP16 decoding from 102.7 to 13.1 ms and total warmed Eynollah recognition from 573 to 467 ms. Those numbers exclude layout and startup.

### Default segmentation: E3 fused FP32

The `--layout` flag controls the two B3 segmentation networks independently of the recognizer. The default is `mlx-fused` (E3) for both networks. Use `--layout cpu` for the ONNX reference. To convert the pinned ONNX models from the README once, use an isolated project-local package directory:

```bash
(
  set -e
  source kraken-env.sh
  uv pip install --target tmp/layout-export onnx==1.24.0
  PYTHONPATH=tmp/layout-export python3 export_layout_mlx.py
  python3 -m unittest test_layout_mlx
  python3 dual_ocr.py -o tmp/layout-mlx annoshow-plus.jpeg
)
```

The exporter checks the SHA-256 of both ONNX files and writes separate SafeTensors under `models/`. No ONNX conversion is needed at runtime. Tiling, overlap blending, thresholds, region reconstruction and line cropping use the same code as the CPU reference. The optional `--layout mlx-fp16` is less faithful: on 12 local pages FP32 retained all 2,179 boxes and 2,178 byte-identical enhanced crops, while FP16 retained 2,162 boxes and 1,293 identical crops. Use FP32 when testing the port. With the original Experiment B artifacts available, reproduce the comparison using `python3 benchmark_layout_mlx.py mlx-fp32`.

### Profile segmentation tiles

Run `python3 profile_layout_mlx.py tmp/heldout/1912-07_page09-levels.png` in the sourced environment, or supply another already-enhanced full page. Add `--small --runs 5` to alternate batches 1 and 2 without the memory-heavy larger batches. The full sweep tests text-line batches 1/2/4/8 and region batches 1/2/4. These settings are for measurement only. Production layout uses one tile at a time.

Results appear under `tmp/port/<stem>-profile*.json`. Each network has its own unrecorded warmup per batch size. Per-pass wall time includes resizing, blending and mask creation. Network time includes input conversion, GPU synchronization and output materialization. Peak memory is MLX active memory, not process RSS. Pixel differences are against the first single-tile mask. Separate synchronized stage measurements use just the first tile of each network, not the whole page. The decoder groups include resizing, skip connections and convolutions; the last group also includes the classifier and softmax. Region reconstruction is measured separately. Enhancement, line extraction and recognition are excluded.

### Experiment E: fused FP32 layout

Use `python3 dual_ocr.py --layout mlx-fused -o tmp/fused annoshow-plus.jpeg` after exporting the layout weights. This option runs the E3 decoder in both networks. It uses the same FP32 weights as `--layout mlx-fp32` (E0). A Metal kernel writes the 2× bilinear resize and skip features into the convolution input in one pass. It preserves MLX's half-pixel coordinates, clipping and vertical-then-horizontal arithmetic. It requires MLX Metal JIT support. If unavailable, select `--layout mlx-fp32` or `--layout cpu`. E3 runs automatically when `--layout` is omitted.

For the fastest measured variant, use `--layout mlx-split` (E5). It keeps all weights in FP32, but replaces the last 67-channel convolution with the sum of 64-channel and 3-channel convolutions. The different summation order can change low-order probability bits. Both E3 and E5 matched the original MLX masks and paired crops across 12 tested pages. For strict numerical comparisons prefer E3.

To reproduce the decoder experiment from the sourced environment:

```bash
python3 -m unittest test_layout_mlx
python3 benchmark_decoder.py tmp/heldout/1912-07_page09-levels.png
python3 validate_decoder.py
python3 decoder_ocr.py
```

The first benchmark accepts any enhanced full page. It freezes features from one tile per model and interleaves six timed runs after warmup. E1 compiles the stock blocks, E2 uses Metal resize, E3 fuses resize and concatenation, E4 adds a half-precision last 3×3 convolution to E3, and E5 splits that last convolution into separate feature and skip convolutions in FP32. The operation breakdown uses separate synchronized runs; it is not part of the timing comparison.

The last two commands need matching Experiment B files in `tmp/heldout` and `tmp/test-samples`. They compare E3–E5 with the stock MLX FP32 path, **not** with CPU layout. Page timings include both masks but exclude enhancement, region reconstruction, crop extraction and OCR. The replay checks only changed pairs in matched subset batches and is not a ground-truth accuracy score. Results go to `tmp/decoder/`: per-network JSON, `pages.json`, paired crop images and `ocr.json`.
