"""Isolate FP32 tile batching from stage profiling. Run from the repository root."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import mlx.core as mx
import numpy as np
from PIL import Image

from b3_regions import regions
from eynollah_lines import line_mask
from layout_regions import region_mask
from mlx_layout import LayoutNetwork


class TimedTiles:
    def __init__(self, net):
        self.net = net
        self.seconds = 0
        self.count = 0
        self.sample = None

    def batch(self, tiles):
        if self.sample is None:
            self.sample = tiles
        start = perf_counter()
        probs = np.asarray(self.net.forward(tiles))
        self.seconds += perf_counter() - start
        self.count += len(tiles)
        return probs

    def __call__(self, tile):
        return self.batch(tile[None])[0]


def profile(net, tile, runs):
    # Deliberate barriers only in the separate layer-level diagnostic.
    results = defaultdict(list)
    def mark(label, *states):
        nonlocal start
        mx.eval(*states)
        now = perf_counter()
        results[label].append(now - start)
        start = now
    for _ in range(runs + 1):
        start = perf_counter()
        net.forward(tile, mark=mark)
    return {k: median(v[1:]) for k, v in results.items()}


def measure(net, kind, page, batch):
    timer = TimedTiles(net)
    mx.reset_peak_memory()
    start = perf_counter()
    if kind == 'textline':
        mask = line_mask(Image.fromarray(page), timer, batch)
    else:
        mask = region_mask(page, 'main', net.size, timer, batch)
    elapsed = perf_counter() - start
    return mask, timer.sample, dict(total=elapsed, network=timer.seconds,
                                    host=elapsed-timer.seconds, tiles=timer.count,
                                    peak_mib=mx.get_peak_memory()/2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Enhanced grayscale page')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--small', action='store_true', help='Retest only batches 1 and 2')
    args = parser.parse_args()
    gray = cv2.imread(str(args.source), 0)
    if gray is None or args.runs < 1:
        parser.error('Provide a readable page and a positive run count')
    suffix = '-small' if args.small else ''
    out = Path('tmp/port') / (args.source.stem + '-profile' + suffix + '.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {'source': str(args.source), 'runs': args.runs}
    masks = {}
    for kind, batches in [('textline', [1, 2, 4, 8]), ('main', [1, 2, 4])]:
        if args.small:
            batches = [1, 2]
        net = LayoutNetwork(kind)
        scores = data[kind] = {b: [] for b in batches}
        for run in range(args.runs + 1):
            order = batches[run % len(batches):] + batches[:run % len(batches)]
            for batch in order:
                mask, sample, row = measure(net, kind, gray, batch)
                if run == 0 and batch == 1:
                    masks[kind] = mask
                    tile = sample
                row['different_pixels'] = int(np.count_nonzero(mask != masks[kind]))
                if run:
                    scores[batch].append(row)
                print(kind, run, batch, row, flush=True)
        data[kind+'_stages'] = profile(net, tile, args.runs)
        out.write_text(json.dumps(data, indent=2))
        del net
        mx.clear_cache()
    data['regions'] = []
    for _ in range(args.runs):
        start = perf_counter()
        regions(masks['main'], masks['textline'])
        data['regions'].append(perf_counter()-start)
    out.write_text(json.dumps(data, indent=2))
    print(out)


if __name__ == '__main__':
    main()
