"""Replay production layout with provenance tags in place of crop payloads."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from fraktur_ocr.pipeline import load_layout, line_mask, enhance, regions, components, crop
from fraktur_ocr.layout.recovery import merge, windows


def capture(page, out, layout):
    source = Path(page['source'])
    with Image.open(source) as im:
        original = np.asarray(im.convert('L'))
    with TemporaryDirectory(dir='tmp') as work:
        gray = cv2.imread(str(enhance(source, Path(work))), 0)
    h, w = original.shape
    assert gray.shape == (h, w) == (page['height'], page['width'])
    views = []

    def view(left, right):
        i = len(views)
        g = gray[:, left:right]
        mask = line_mask(Image.fromarray(g), layout[0])
        main = layout[1](g)
        labels = regions(main, mask)
        cc, stats, groups = components(mask, labels)
        np.savez_compressed(out / f'view{i}.npz', main=main, lines=mask, labels=labels, cc=cc)
        rows = []
        for rid, group in groups:
            pair = crop(g, cc, stats, group, original=original[:, left:right])
            if pair is not None:
                rows.append((rid, pair[0], (i, rid, group), None))
        views.append(dict(left=left, right=right, shape=mask.shape, candidates=len(rows)))
        return rows

    mode = page['segmentation']
    base = view(0, w)
    strips = [(x, r, view(x, r)) for x, r in windows(w, mode)]
    rows = merge(base, strips, w, gray=gray, prefer_strips=mode == 'quarters')
    for line, (rid, box, tag, _) in zip(page['lines'], rows, strict=True):
        if (line['region'], line['box']) != (rid, list(box)):
            raise ValueError(f"Layout mismatch {source} line {line['id']}; refresh batch OCR")
        line['view'], line['local_region'], line['components'] = tag
    page['views'] = views
    (out / 'trace.json').write_text(json.dumps(page, ensure_ascii=False, default=int))
    print(source.stem, len(rows), 'matched', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, default=Path('tmp/1913-02/ocr'))
    p.add_argument('--out', type=Path, default=Path('tmp/phase-k'))
    p.add_argument('--pages', default='09,03,01,02,10,13,17,21,23,19,20')
    args = p.parse_args()
    events = {Path(e['source']).stem: e for e in map(json.loads, (args.batch/'manifest.jsonl').read_text().splitlines())}
    layout = load_layout('mlx-fused')
    for n in args.pages.split(','):
        key = f'page{int(n):02}'
        event = events[key]
        page = json.loads((args.batch/event['directory']/'lines.json').read_text())
        digest = hashlib.sha256(Path(page['source']).read_bytes()).hexdigest()
        if digest != event['source_sha256']:
            raise ValueError('Scan changed: '+key)
        page['source_sha256'] = digest
        folder = args.out/key
        folder.mkdir(parents=True, exist_ok=True)
        capture(page, folder, layout)


if __name__ == '__main__':
    main()
