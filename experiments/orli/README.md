# Orli high-resolution ordered baselines · local screen

**Do not use this configuration for order.** Kraken 7.0.3, Orli `f495aeede391640aedab9ab552ac0099d6e25a6c`, Torch 2.12.0, BF16 mixed on Apple MPS: all three full scans hit the default 768-line cap without EOS. The decoder repeatedly drew lines over small parts of the page. Even a simple 20-line synthetic page failed this way. This is a failed local inference configuration, not evidence about intrinsic model quality or a representative benchmark. Validate against a known-good upstream runtime before trying to improve matching or fine-tune.

|Phase M page|Input W×H|Predict s|L3 matches / rows|Stricter matches|Within seams covered|Cross seams covered|Median y range, final 256 predictions|
|---|---|---:|---:|---:|---:|---:|---|
|09|2657×3702|86.62|8/176|6|1/145|0/2|835–856|
|10|2675×3690|79.97|0/167|0|0/148|0/2|397–695.5|
|20 pattern|9278×6342|80.34|4/286|2|0/113|0/2|1497–1551|

Only **12/629** rows matched (12/2304 predictions), 8 under tighter gates. The only covered within-unit seam, 09 `16→17`, was both forward and immediately adjacent (ranks 7→8). **No cross-unit direction or adjacency is scorable**, not six errors. On 09 `17→33` (aus⸗ / gestatteten) only 17 matched. The synthetic control (Times New Roman, 20 evenly spaced lines, intended y=180…1700) took 80.58 s; its first three predictions start near y=340,571,743 and 197 of its final 256 median y values fell between 1200 and 1240. Runaway generation is visible independently of the matcher.

## Controls and scoring

These are agreements with the frozen M seams, not accuracy. Original ID order agrees by construction with all 406 within-unit seams and 6/6 cross directions, 5/6 cross adjacencies. Sorting by box top then left still gets 406 within directions but only 120 adjacencies, 3/6 cross directions and 2/6 cross adjacencies. It reverses both 10 joins, including `129→130` (Trag⸗ / unterrock). The earlier Eynollah direction probe (`tmp/flow/order.log`) agrees on 5/6; like top-left it opposes 20 `133→134` (Stoff, 80 cm breit / (Abb. 114.)). None establishes article continuity.

Greedy one-to-one matching minimizes `1 − horizontal IoU + vertical error` (median predicted y vs 75% of line box height from its top, absolute difference divided by box height); require IoU ≥ .50 and error ≤ .40, then repeat at .70/.25. This can miss rotated, merged, split or displaced lines. Count positive rank gaps as forward and +1 as adjacent **without removing intervening unmatched predictions**. Uncovered seams abstain. Controls recover ranks from projected synthetic baselines on all 629 rows and check missing, reversed and gapped pairs.

## Runtime checks

[Published model](https://zenodo.org/records/20558179) verified: 594,442,756 bytes, MD5 `a9a6b0caf497203e758dbd4fc624af10`. Disabled timm's redundant pretrained fetch; verified loaded serialized state against the checkpoint before preparing for inference. The first assertion used internal parameter names instead of serialized FusionLayer keys; fixed before inference. Kraken model loader and native Orli `predict` preserve decoder order without task-level sorting, polygonization or OCR. Batch one, two CPU threads, MPS allocator fraction .20. Model load/check/prepare 2.20 s excluding imports and file hash. Synchronized prediction times exclude JPEG decoding; process peak RSS ~2175 MiB on MPS, **not** total accelerator memory. A full CPU run was stopped after >3 minutes still encoding page 09. CPU and MPS operator probes both passed under the installed Torch 2.12; this alone does not validate end-to-end numerics.

The [upstream README](https://github.com/mittagessen/orli/tree/f495aeede391640aedab9ab552ac0099d6e25a6c) warns of runaway generation outside BF16. Use Fabric `bf16-mixed` **and** explicit device BF16 autocast around native `predict`: upstream `prepare_for_inference` sets Fabric precision but `predict` does not itself wrap the forward pass in autocast. The regression/refinement head explicitly runs FP32 upstream. Use the supplied `get_default_transforms`: resize full image to H×W 1920×1440, scale to float and ImageNet normalize, not a thumbnail or letterbox. See `tmp/orli/src/orli/{orli,dataset,fusion}.py`.

**12-step cross-check, real page 09.** Capped MPS exactly reproduced the first 12 full-run polylines (all sampled coordinates). Against the same cap on CPU, absolute coordinate difference median 0 px, max 46 px. The first three left endpoints are identical on CPU and MPS: (366,208), (366,301), (365,397). By index 10 the start x differs by 46 px (625 CPU vs 671 MPS). CPU took 226.63 s and peaked at 4055 MiB RSS, MPS 2.20 s with preprocessing checked immediately beforehand. No inference about later CPU EOS or a GPU-specific cause follows from these early similarities. In that MPS check the upstream transform on the grayscale JPEG produced `[3,1920,1440]` FP32 identical to explicit RGB conversion (max difference 0); autocast was enabled with BF16 and hooks confirmed BF16 output at the first convolution and first decoder MultiHeadAttention. No independent reference implementation was run.

## Reproduce from repository root

All outputs local in `tmp/orli/`; start fresh or move prior run JSON aside, as the runner refuses overwrites. Setup already completed here. No page uploads. `setup.sh model` resumes a short `model.part`; after a dropped Zenodo connection at byte 413262837, one resume succeeded. Only discard a bad full-length file after checking its hash. `setup.sh install` uses an isolated uv Python 3.12 env. Ordinary uv network installs were very slow; for the actual run, after resolving and stopping the slow install, used the IPv4 fallback below. All 86 wheel hashes checked; `uv pip check` passed for 87 packages including Orli. See `tmp/orli/{pins,packages}.txt`.

```bash
bash experiments/orli/setup.sh install
bash experiments/orli/setup.sh model
py=tmp/orli/env/bin/python
$py -Bu experiments/orli/probe.py cpu mps
$py -B experiments/orli/compare.py
$py -Bu experiments/orli/run.py --device mps 09 10 20
$py -B experiments/orli/compare.py --device mps
$py -Bu experiments/orli/run.py --device mps simple
$py -Bu experiments/orli/run.py --device cpu --limit 12 09
$py -Bu experiments/orli/run.py --device mps --limit 12 09
$py -B experiments/orli/diagnose.py
```

Optional fallback **instead of continuing** an already-resolved install (uv `wheels-v8` metadata must exist):

```bash
(
  set -e
  cd tmp/orli
  export UV_CACHE_DIR=$PWD/cache UV_CONCURRENT_INSTALLS=2
  printf './src\nkraken==7.0.3\n' >in.txt
  uv pip compile --offline --python env/bin/python --generate-hashes in.txt -o pins.txt
  env/bin/python -B ../../experiments/orli/wheels.py
  uv pip install --offline --python env/bin/python ./src wheels/*.whl
  uv pip check --python env/bin/python
  uv pip freeze --python env/bin/python >packages.txt
)
```

Evidence: `tmp/orli/mps-*.json`, `tmp/orli/mps.log`, `tmp/orli/compare.log`, `tmp/orli/controls.log`, `tmp/orli/simple.log`, `tmp/orli/probe-kraken.log`, `tmp/orli/probe-mps.log`, `tmp/orli/cpu12.log`, `tmp/orli/mps12.log`, `tmp/orli/diagnose.log`.
