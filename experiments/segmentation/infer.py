"""Experiment G. Run from project root with PYTHONPATH=. and kraken-env.sh sourced."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import cv2
import numpy as np
from skimage.morphology import skeletonize
from fraktur_ocr.enhance import enhance
from fraktur_ocr.layout import tiles
from fraktur_ocr.layout.decoder import FusedLayout
from fraktur_ocr.layout.regions import regions
from fraktur_ocr.layout.crops import components, crop

ROOT = Path('tmp/segG')
CACHE = ROOT / 'cache'
SCANS = Path('tmp/test-samples/bazar')


def resize(a, width, method=cv2.INTER_NEAREST):
    return cv2.resize(a, (width, round(a.shape[0]*width/a.shape[1])), interpolation=method)


def shifted(size, tile):
    # Same tile size and boundary coverage; offset interior grid by half a stride.
    grid = tiles_starts(size, tile)
    return np.unique(np.r_[0, (grid[1:] + grid[:-1]) // 2, size-tile])


tiles_starts = tiles.starts


def detect(gray, net, width, main=False, shift=False):
    image = resize(gray, width, cv2.INTER_AREA)
    h,w = image.shape
    if h < net.size[0] or w < net.size[1]:
        image = cv2.copyMakeBorder(image, 0, max(0, net.size[0]-h), 0, max(0, net.size[1]-w), cv2.BORDER_CONSTANT, value=255)
    with patch.object(tiles, 'starts', shifted if shift else tiles_starts):
        scores = tiles.blended_scores(image, net.size, net)[:h,:w]
    before = (scores.argmax(2) == 1).astype('B')
    border = skeletonize(scores[:,:,4 if main else 2] >= .1).astype('B')
    mask = before & (1 - cv2.dilate(border, np.ones((3,3),'B')))
    # Keep B3's geometric thresholds in the same 2000px coordinate system.
    size = (2000, round(gray.shape[0]*2000/gray.shape[1]))
    if main:
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return mask, cv2.resize(np.rint(scores[:,:,1]*255).astype('B'), size), before


def cache_page(src, main_net, line_net):
    stem = src.stem
    sides = 2 if json.loads((Path('tmp/bazar')/stem/'lines.json').read_text())['landscape_split'] else 1
    files = [CACHE/f'{stem}-{s}.npz' for s in range(sides)]
    if all(f.exists() for f in files):
        return files
    with TemporaryDirectory(dir='tmp') as work:
        gray = cv2.imread(str(enhance(src, Path(work))), 0)
    for file,g in zip(files, np.array_split(gray, sides, axis=1)):
        main,regionprob,_ = detect(g, main_net, 1200, True)
        lines,prob,pre = detect(g, line_net, 2000)
        temp = file.with_suffix('.part')
        with temp.open('wb') as f:
            np.savez(f,gray=g,main=main,lines=lines,prob=prob,regionprob=regionprob,pre=pre)
        temp.replace(file)
    return files


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-only',action='store_true')
    parser.add_argument('--pattern',default='*.jpg')
    args=parser.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(3)
    main,line = FusedLayout('main'),FusedLayout('textline')
    print(main.size,line.size,flush=True)
    for src in sorted(SCANS.glob(args.pattern)):
        start=monotonic()
        files=cache_page(src,main,line)
        if not args.cache_only:
            from scales import sweep
            sweep(src.stem,files,main,line)
        print(src.stem,round(monotonic()-start,2),flush=True)


if __name__=='__main__':
    run()
