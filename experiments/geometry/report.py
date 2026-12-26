"""Build static file:// review; no inference. Exact K3 geometry lives in the view rasters."""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def levels(image):
    # One linear transfer for all channels, measured from native luminance.
    counts = np.cumsum(image.convert('L').histogram())
    lo, hi = map(int, np.searchsorted(counts, counts[-1] * np.array([.002, .99])))
    if hi - lo < 32:
        lo, hi = 0, 255
    lut = np.clip(np.round((np.arange(256) - lo) * 255 / (hi - lo)), 0, 255)
    return image.point(lut.astype('B').tolist() * len(image.getbands())), [lo, hi]


def rings(mask, x, y):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # All rings in one even-odd path, including interior holes.
    return [(cv2.approxPolyDP(c, 1, True)[:, 0] + [x, y]).tolist()
            for c in contours if cv2.contourArea(c) >= 2]


def rectangle(box):
    x, y, r, b = box
    return [[x, y], [r, y], [r, b], [x, b]]


def local_mask(labels, ids, view, height):
    selected = np.isin(labels, ids).astype('B')
    x, y, w, h = cv2.boundingRect(selected)
    sx = (view['right'] - view['left']) / labels.shape[1]
    sy = height / labels.shape[0]
    l, t = round(x * sx), round(y * sy)
    shape = (round((x+w)*sx)-l, round((y+h)*sy)-t)
    return l + view['left'], t, cv2.resize(selected[y:y+h, x:x+w], shape, interpolation=cv2.INTER_NEAREST)


def geometry(rows, data, view, height):
    rid = rows[0]['local_region']
    assert all((l['view'], l['local_region']) == (rows[0]['view'], rid) for l in rows)
    x, y, raw = local_mask(data['labels'], [rid], view, height)
    cx, cy, strokes = local_mask(data['cc'], [c for l in rows for c in l['components']], view, height)
    xs, ys, rs, bs = zip(*(l['box'] for l in rows))
    bounds = [min(xs), min(ys), max(rs), max(bs)]
    left, top = min(x, cx, bounds[0]), min(y, cy, bounds[1])
    right = max(x+raw.shape[1], cx+strokes.shape[1], bounds[2])
    bottom = max(y+raw.shape[0], cy+strokes.shape[0], bounds[3])
    k1 = np.zeros((bottom-top, right-left), 'B')
    k2, k3, support = (np.zeros_like(k1) for _ in range(3))
    k1[bounds[1]-top:bounds[3]-top, bounds[0]-left:bounds[2]-left] = 1
    for a, b, c, d in zip(xs, ys, rs, bs):
        k2[b-top:d-top, a-left:c-left] = 1
    k3[y-top:y-top+raw.shape[0], x-left:x-left+raw.shape[1]] = raw
    support[cy-top:cy-top+strokes.shape[0], cx-left:cx-left+strokes.shape[1]] = strokes
    # Grow only retained line evidence, not all lines seen by the same strip.
    pad = max(2, round(.18 * np.median(np.subtract(bs, ys))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*pad+1, 2*pad+1))
    k4 = k3 & cv2.dilate(support, kernel) & cv2.dilate(k2, kernel)
    return left, top, bounds, [k1, k2, k3, k4]


def report(folder):
    page = json.loads((folder/'trace.json').read_text())
    width, height = page['width'], page['height']
    groups = defaultdict(list)
    for row in page['lines']:
        groups[row['region']].append(row)
    with Image.open(page['source']) as image:
        source = image.convert('RGB') if image.mode != 'L' else image.copy()
    adjusted, endpoints = levels(source)
    adjusted.save(folder/'levels.jpg', quality=95, subsampling=0)
    shutil.copyfile(page['source'], folder/'source.jpg')
    thumb = adjusted.copy()
    thumb.thumbnail((210, 260))
    thumb.save(folder/'thumb.jpg', quality=88)
    # Diagnostic only: dark pixels include art and can miss faint lettering.
    dark = (np.asarray(adjusted.convert('L')) < 102).astype('B')
    del adjusted, source
    centers = np.array([[(x+r)//2, (y+b)//2, l['region']] for l in page['lines']
                        for x, y, r, b in [l['box']]], dtype=int).reshape(-1, 3)
    result = []
    for i, view in enumerate(page['views']):
        with np.load(folder/f'view{i}.npz') as file:
            data = dict(file)
        for key in ['main', 'lines', 'labels']:
            mask = data[key]
            rgba = np.zeros((*mask.shape, 4), 'B')
            rgba[..., 3] = (mask > 0) * 255
            if key == 'labels':
                for channel, step in enumerate([73, 151, 43]):
                    rgba[..., channel] = (mask * step) % 211 + 40
            else:
                rgba[..., :3] = [202, 101, 0] if key == 'main' else [51, 42, 241]
            if not cv2.imwrite(str(folder/f'{key}{i}.png'), rgba):
                raise OSError(folder)
        for rid, rows in groups.items():
            if rows[0]['view'] != i:
                continue
            x, y, bounds, masks = geometry(rows, data, view, height)
            other = centers[centers[:, 2] != rid]
            xx, yy = other[:, 0]-x, other[:, 1]-y
            inside = (xx >= 0) & (yy >= 0) & (xx < masks[0].shape[1]) & (yy < masks[0].shape[0])
            ink = dark[y:y+masks[0].shape[0], x:x+masks[0].shape[1]]
            stats = [dict(dark_inside=int((ink & masks[1] & m).sum()),
                          dark_outside=int((ink & ~masks[1] & m).sum()), area=int(m.sum()), foreign=int(m[yy[inside], xx[inside]].sum()),
                          outside=int((m & ~masks[1]).sum())) for m in masks]
            lines = [{k: l[k] for k in ['id','box','text','conflict','components']} for l in rows]
            result.append(dict(id=rid, view=i, local=rows[0]['local_region'], lines=lines,
                               box=bounds, stats=stats, paths=[[rectangle(bounds)],
                               [rectangle(l['box']) for l in rows], rings(masks[2], x, y), rings(masks[3], x, y)]))
    result.sort(key=lambda r: r['lines'][0]['id'])
    obj = dict(width=width, height=height, levels=endpoints, views=page['views'], regions=result,
               mode=page['segmentation'], sha256=page['source_sha256'])
    (folder/'geometry.json').write_text(json.dumps(obj, ensure_ascii=False, separators=(',', ':')))
    print(folder.name, len(result), 'regions', endpoints, flush=True)


def build(root, refresh=False):
    pages = {}
    for trace in sorted(root.glob('page*/trace.json')):
        f = trace.parent
        dest = f/'geometry.json'
        if refresh or not dest.exists() or trace.stat().st_mtime > dest.stat().st_mtime:
            report(f)
        pages[f.name] = json.loads(dest.read_text())
    if not pages:
        raise ValueError('No traces')
    template = Path(__file__).with_name('viewer.html').read_text()
    template = template.replace('/*SCAN_CONTROLS*/', (Path(__file__).parents[1]/'scan_controls.js').read_text())
    payload = json.dumps(pages, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    (root/'index.html').write_text(template.replace('/*PAGES*/', payload))
    regions = [r for p in pages.values() for r in p['regions']]
    print(len(pages), 'pages', len(regions), 'regions', sum(len(r['lines']) for r in regions), 'lines')
    for i in range(4):
        stats = [r['stats'][i] for r in regions]
        print(f'K{i+1}', 'foreign centers', sum(s['foreign'] for s in stats), 'affected regions',
              sum(s['foreign'] > 0 for s in stats), 'area', sum(s['area'] for s in stats),
              'outside line boxes', sum(s['outside'] for s in stats),
              'dark inside', sum(s['dark_inside'] for s in stats),
              'dark outside', sum(s['dark_outside'] for s in stats))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('tmp/phase-k'))
    p.add_argument('--refresh', action='store_true')
    args = p.parse_args()
    build(args.out, args.refresh)
