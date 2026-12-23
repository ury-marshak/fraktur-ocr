"""Compare full-page MLX B3 segmentation with the saved CPU masks, before recognition."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from dual_ocr import components, crop, line_mask, load_layout, regions


def crops(gray, lines, labels):
    cc, stats, groups = components(lines, labels)
    result = []
    for region, group in groups:
        pair = crop(gray, cc, stats, group)
        if pair is not None:
            box, image = pair
            result.append((region, box, image.tobytes()))
    return result


def measure(page, predict_tile, predict_regions):
    year = page.name[:4]
    folder = Path('tmp/expB') / year
    gray = cv2.imread(str(page), 0)
    cpu_lines, cpu_main = [cv2.imread(str(folder / f'{name}.png'), 0) // 255 for name in ('lines', 'main')]
    cpu_labels = cv2.imread(f'tmp/expB/B3/{year}.png', -1)
    start = perf_counter()
    mask = line_mask(Image.fromarray(gray), predict_tile)
    middle = perf_counter()
    main = predict_regions(gray)
    end = perf_counter()
    labels = regions(main, mask)
    baseline = crops(gray, cpu_lines, cpu_labels)
    current = crops(gray, mask, labels)
    return dict(year=year, line_s=middle-start, region_s=end-middle,
                line_pixels=int(np.count_nonzero(mask != cpu_lines)),
                region_pixels=int(np.count_nonzero(main != cpu_main)),
                label_pixels=int(np.count_nonzero(labels != cpu_labels)),
                baseline=len(baseline), detected=len(current),
                same_boxes=sum(a[:2] == b[:2] for a, b in zip(baseline, current)),
                same_crops=sum(a == b for a, b in zip(baseline, current)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['cpu', 'mlx-fp32', 'mlx-fp16', 'mlx-fused', 'mlx-split'])
    parser.add_argument('--year', default='*')
    args = parser.parse_args()
    layout = load_layout(args.backend)
    pages = sorted(Path('tmp/heldout').glob(f'{args.year}-*-levels.png'))
    if not pages:
        parser.error('No prepared heldout pages found')
    output = Path('tmp/port') / f'layout-{args.backend}-{args.year.replace("*", "all")}.json'
    output.parent.mkdir(exist_ok=True, parents=True)
    results = []
    for page in pages:
        row = measure(page, *layout)
        print(row, flush=True)
        results.append(row)
        output.write_text(json.dumps(results, indent=2))
