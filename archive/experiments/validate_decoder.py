"""Replay FP32 segmentation on paired pages. Compare each variant with MLX, not CPU."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import mlx.core as mx
import numpy as np
from PIL import Image

from dual_ocr import components, crop, regions, line_mask, region_mask
from layout_decoder import ExperimentalLayout
from mlx_layout import LayoutNetwork


ROOT = Path('tmp/decoder')


def extract(gray, raw, mask, labels):
    cc, stats, groups = components(mask, labels)
    pairs = []
    for region, group in groups:
        pair = crop(gray, cc, stats, group, original=raw)
        if pair is not None:
            box, enhanced, original = pair
            pairs.append((region, box, enhanced, original))
    return pairs


def masks(gray, nets):
    lines, main = nets
    start = perf_counter()
    mask = line_mask(Image.fromarray(gray), lines)
    middle = perf_counter()
    area = region_mask(gray, 'main', main.size, main)
    end = perf_counter()
    return mask, area, dict(line_s=middle-start, region_s=end-middle, total=end-start)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    kinds = ('textline', 'main')
    baseline = [LayoutNetwork(k) for k in kinds]
    variant = [ExperimentalLayout(k) for k in kinds]
    pages = sorted(Path('tmp/heldout').glob('*-levels.png'))
    if not pages:
        raise SystemExit('Missing prepared experiment B pages')
    arms = ['E0', 'E3', 'E4', 'E5']
    results = []
    for i, path in enumerate(pages):
        year = path.name[:4]
        gray = cv2.imread(str(path), 0)
        raw = cv2.imread(str(Path('tmp/test-samples') / (path.stem.removesuffix('-levels')+'.jpg')), 0)
        assert raw.shape == gray.shape
        if not i:
            for arm in arms:
                for net in variant:
                    net.arm = arm
                for net in baseline if arm == 'E0' else variant:
                    net(np.zeros((*net.size, 3), np.float32))
        offset = i % len(arms)
        outputs = {}
        for arm in arms[offset:] + arms[:offset]:
            for net in variant:
                net.arm = arm
            mx.reset_peak_memory()
            outputs[arm] = masks(gray, baseline if arm == 'E0' else variant)
            outputs[arm][2]['peak_mib'] = mx.get_peak_memory()/2**20
        lines, area, _ = outputs['E0']
        labels = regions(area, lines)
        ref = extract(gray, raw, lines, labels)
        for arm in arms:
            lm, rm, row = outputs[arm]
            boxes = regions(rm, lm)
            current = extract(gray, raw, lm, boxes) if arm != 'E0' else ref
            changed = []
            same_boxes = 0
            for idx, (a, b) in enumerate(zip(ref, current)):
                same_boxes += int(a[:2] == b[:2])
                if a[:2] != b[:2] or not np.array_equal(a[2], b[2]) or not np.array_equal(a[3], b[3]):
                    changed.append(idx)
                    for key, pair in [('E0', a), (arm, b)]:
                        dest = ROOT / f'{key}-{year}-{idx}'
                        pair[2].save(str(dest)+'-enh.png')
                        Image.fromarray(pair[3]).save(str(dest)+'-raw.png')
            row.update(year=year, arm=arm, lines=len(current), same_boxes=same_boxes, changed=changed,
                       line_pixels=int(np.count_nonzero(lm != lines)), region_pixels=int(np.count_nonzero(rm != area)),
                       label_pixels=int(np.count_nonzero(boxes != labels)))
            results.append(row)
            print(year, arm, round(row['total'], 3), len(changed), 'changed', flush=True)
        (ROOT/'pages.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
