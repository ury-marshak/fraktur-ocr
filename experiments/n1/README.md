# N1 · Visual controls for Fraktur OCR review

From the project root, with the M5 development scans, manifest and batch results in place, and the sibling historical-pages checkout with its built Rust Sauvola kernel:

```bash
(source kraken-env.sh && python3 -m experiments.n1.build)
open tmp/n1/index.html
```

This is a local viewer, not an OCR run or publication pipeline. Select a scan, click near a detected line or step through recorded conflicts. The overview can switch treatments; all four detail windows show identical native bounds plus context, not deskewed recognition inputs. At 100% and 200% the windows scroll horizontally together. The original links to the corpus JPEG. Keep the output in place.

The M3.5 variants call the parent project's page levels (A2) and V3 illumination normalization without artwork masks (A3). A6 displays the mean 2×2 ink coverage of the parent's high-resolution text mask on A3. None represents a finished Hybrid V3 page: there is no artwork routing, grain reconstruction or compositing. Do not infer artwork ownership or removal permissions from these previews.

Six development scans, 1,023 detections, 237 stored conflicts. These are not error counts or a comparison of recognition accuracy. On `1912-07_page09` line 87, compare the pattern-sheet number with the figure range immediately below it. On `1919-01_page18` the sideways print is cut across by horizontal boxes (115 conflicts in 119 detections). Test rotation before detection, mapping results back to native coordinates; keep this diagnostic example separate from independent validation.
