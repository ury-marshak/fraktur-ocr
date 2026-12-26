"""Local layout screen on fixed L3 centers, never raw OCR or network."""
import json
import os
from pathlib import Path
import runpy
import sys

import cv2
from PIL import Image

cv2.setNumThreads(2)
P = Path(os.environ['P'])
SHARE = P / '.venv/share'
OUT = Path('tmp/multiview')
PAGES = ['09', '10', '19', '20', '21']


def page(n):
    return Path('tmp/phase-m/page' + n)


def detector(name):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if name == 'pp':
        load = runpy.run_path(str(SHARE / 'pp-doclayoutv3/run.py'))['load_detector']
        predict = load('gpu', .35, 2)
        return lambda im: predict(im)[0]
    assert name == 'heron'
    sys.path.insert(0, str(P / 'src'))
    import pulp_layout
    labels = json.loads((SHARE / 'docling-heron/reference/config.json').read_text())['id2label']
    return lambda im: [dict(label=labels[str(k)], score=s, bbox=b)
                       for k,s,b in pulp_layout.detect(im)['detections']]


def spans(length, count):
    # Pad each equal cell by 1/6 on both ends, clamping at page edges.
    return [(max(0, round((i-1/6)*length/count)), min(length, round((i+7/6)*length/count)))
            for i in range(count)]


def run(name):
    predict = detector(name)
    for n in PAGES:
        records = []
        with Image.open(page(n)/'scan.jpg') as im:
            assert im.format == 'JPEG' and max(im.size) <= 9300 and im.width*im.height <= 59_000_000
            nx, ny = (4,3) if n in ('19','20') else (2,2)
            for y,v in spans(im.height, ny):
                for x,u in spans(im.width, nx):
                    with im.crop((x,y,u,v)).convert('RGB') as tile:
                        records.append(dict(window=[x,y,u,v], regions=predict(tile)))
        (OUT/f'{name}{n}.json').write_text(json.dumps(records, allow_nan=False))
        print(name, n, len(records), sum(len(r['regions']) for r in records))


if __name__ == '__main__':
    run(sys.argv[1])
