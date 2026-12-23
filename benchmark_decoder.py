"""Experiment E: compare U-Net variants with identical frozen FP32 encoder features."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import mlx.core as mx
import numpy as np

from layout_decoder import ExperimentalLayout
from mlx_layout import LayoutNetwork


class Capture(ExperimentalLayout):
    def decode_features(self, x, skips):
        mx.eval(x, *skips)
        self.features = x, skips
        return super().decode_features(x, skips)


def run(gray, kind, runs):
    model = Capture(kind)
    h, w = model.size
    width = 2000 if kind == 'textline' else 1200
    scaled = cv2.resize(gray, (width, round(gray.shape[0]*width/gray.shape[1])), interpolation=cv2.INTER_AREA)
    tile = cv2.cvtColor(scaled[:h, :w], cv2.COLOR_GRAY2RGB).astype('f') / 255
    ref = LayoutNetwork(kind)(tile)
    np.testing.assert_array_equal(model(tile), ref)
    decode = super(Capture, model).decode_features
    results = defaultdict(lambda: dict(times=[]))
    arms = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']
    for r in range(runs+1):
        offset = r % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            model.arm = arm
            mx.reset_peak_memory()
            start = perf_counter()
            y = decode(*model.features)
            mx.eval(y)
            elapsed = perf_counter() - start
            row = results[arm]
            if r:
                row['times'].append(elapsed)
            else:
                probs = np.asarray(y)
                row.update(peak_mib=mx.get_peak_memory()/2**20,
                           max_delta=float(np.max(abs(probs-ref))),
                           changed_classes=int(np.count_nonzero(probs.argmax(-1) != ref.argmax(-1))))
                print(kind, arm, row, flush=True)
            del y
    timing = defaultdict(list)
    def mark(index, op, y):
        nonlocal start
        mx.eval(y)
        now = perf_counter()
        timing[f'{index}.{op}'].append(now-start)
        start = now
    model.arm = 'E0'
    model.mark = mark
    for _ in range(runs+1):
        start = perf_counter()
        decode(*model.features)
    for arm, row in results.items():
        row['median_ms'] = median(row['times'])*1000
        print(kind, arm, round(row['median_ms'], 2), 'ms', flush=True)
    return dict(arms=results, stages_ms={k: median(v[1:])*1000 for k,v in timing.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--runs', type=int, default=6)
    args = parser.parse_args()
    gray = cv2.imread(str(args.source), 0)
    if gray is None or args.runs < 1:
        parser.error('Provide an enhanced page and positive runs')
    root = Path('tmp/decoder')
    root.mkdir(parents=True, exist_ok=True)
    for kind in ('textline', 'main'):
        result = run(gray, kind, args.runs)
        (root/f'{args.source.stem}-{kind}.json').write_text(json.dumps(result, indent=2))
        mx.clear_cache()
