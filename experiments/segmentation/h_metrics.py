"""Score cached Phase H windows, development only; no inference or scans.

    source kraken-env.sh && PYTHONPATH=. python3 experiments/segmentation/h_metrics.py
    # Quick subset, without overwriting the main report:
    PYTHONPATH=. python3 experiments/segmentation/h_metrics.py --pages 1913-08_page19 --out tmp/H/check
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
from PIL import Image, ImageDraw

from h0 import CORPUS, MODELS, REF
from h_metrics_report import report

ROOT = Path('tmp/H')
SPLIT = {'bazar-1888-066', 'bazar-1888-221'}
CLASSES = ('text', 'picture', 'pattern', 'paper')
LAYERS = {
    'text': tuple(m for m in MODELS if m != 'historic'),
    'picture': tuple(m for m in MODELS if m != 'eynollah'),
    'line': ('eynollah',), 'advertisement': ('historic',), 'headline': ('historic',),
}
WINDOWS = dict(zip(('H1' + c for c in 'abcdefghij'), (1, 4, 4, 4, 4, 4, 9, 9, 9, 9)))
WINDOWS.update(H2a2=2, H2a3=3, H2b2=2, H2b3=3, H2c23=6, H2c32=6, H2d=5, H2e=13, H2f=4)


def ratio(n, d):
    return n / d if d else None


def target(layer):
    return 'picture' if layer == 'picture' else 'text'


def inputs(root, selected):
    with (CORPUS / 'development.tsv').open() as f:
        dev = {Path(r['file']).stem: r for r in csv.DictReader(f, delimiter='\t')}
    plan = json.loads((root / 'plan.json').read_text())
    if len(dev) != 40 or plan.keys() - dev.keys() or set(selected or []) - dev.keys():
        raise ValueError('Expected only pages from the 40-page development manifest')
    for page, row in dev.items():
        p = plan.get(page)
        if (row['split'] != 'development' or Path(row['file']).parent != Path('development')
                or (p is not None and (p['file'] != row['file'] or p['sha256'] != row['sha256']
                    or p['size'] != [int(row['width']), int(row['height'])]))):
            raise ValueError(f'Inconsistent development plan: {page}')
    refs = {}
    for path in (REF, REF.with_name('h_reference.json')):
        if path == REF or path.exists():
            data = json.loads(path.read_text())
            if data.keys() - dev.keys():
                raise ValueError(f'Non-development reference in {path}')
            refs[path.name] = data
    pages = {}
    for page, row in dev.items():
        if not selected or page in selected:
            pages[page] = dict(size=[int(row['width']), int(row['height'])], category=row['category'],
                               arms=plan.get(page, {}).get('arms', {}))
    return pages, refs


def predictions(path, wanted, size):
    """Read a single snapshot. Never use worker .part files or admit bad windows."""
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError('Not a window map')
    except FileNotFoundError:
        return {}, set()
    except (OSError, ValueError) as exc:
        print(f'Skipping {path}: {exc}', file=sys.stderr)
        return {}, wanted
    valid, invalid = {}, set()
    w, h = size
    for key in data.keys() & wanted:
        v = data[key]
        try:
            l, t, r, b = v['rect']
            if not (key == '-'.join(map(str, v['rect'])) and 0 <= l < r <= w and 0 <= t < b <= h
                    and math.isfinite(v['seconds']) and v['seconds'] >= 0 and isinstance(v['detections'], list)):
                raise ValueError('Invalid window')
            for d in v['detections']:
                x, y, u, z = d['box']
                if not (d['kind'] in (*LAYERS, 'table', 'other') and l <= x < u <= r and t <= y < z <= b
                        and all(l <= a <= r and t <= c <= b for a, c in d.get('polygon') or [])):
                    raise ValueError('Invalid detection')
            valid[key] = v
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            print(f'Skipping {path} window {key}: {exc}', file=sys.stderr)
            invalid.add(key)
    return valid, invalid


def scale(rect, src, dst):
    w, h = src
    a, b = dst
    x, y, r, z = rect
    return round(x*a/w), round(y*b/h), round(r*a/w), round(z*b/h)


def raster(windows, layer, src, size):
    image = Image.new('L', size)
    w, h = src
    a, b = size
    for window in windows:
        rect = scale(window['rect'], src, size)
        left, top, right, bottom = rect
        if left == right or top == bottom:
            continue
        # Draw over existing pixels to preserve overlap. The tile clips inclusive
        # polygon edges that round onto the next window's first row or column.
        tile = image.crop(rect)
        draw = ImageDraw.Draw(tile)
        for d in window['detections']:
            if d['kind'] != layer:
                continue
            points = d.get('polygon') or []
            if len(points) >= 3:
                draw.polygon([(round(x*a/w)-left, round(y*b/h)-top) for x, y in points], fill=1)
            else:
                x, y, r, z = scale(d['box'], src, size)
                tile.paste(1, (x-left, y-top, r-left, z-top))
        image.paste(tile, rect)
    return np.asarray(image)


def references(page, sources, size):
    """Merge by page and class. Keep patch identities but count overlapping pixels once."""
    boxes = {k: [] for k in CLASSES}
    for data in sources.values():
        if page not in data:
            continue
        ref = data[page]
        w, h = ref['size']
        for k in CLASSES:
            for box in ref.get(k, []):
                x, y, r, b = box
                mapped = scale(box, (w, h), size)
                if not (0 <= x < r <= w and 0 <= y < b <= h and mapped[0] < mapped[2] and mapped[1] < mapped[3]):
                    raise ValueError(f'Invalid or subpixel {page} {k} patch {box} at {size}')
                if mapped not in boxes[k]:
                    boxes[k].append(mapped)
    masks = {}
    for k, rects in boxes.items():
        if rects:
            mask = np.zeros(size[::-1], dtype=bool)
            for x, y, r, b in rects:
                mask[y:b, x:r] = True
            masks[k] = mask
    return boxes, masks


def pack(mask):
    # A lossless bit for every selected raster pixel, in the same order for every arm.
    return int.from_bytes(np.packbits(mask).tobytes(), 'little')


def hits(patches, areas):
    return sum(1 << i for i, (p, n) in enumerate(zip(patches, areas)) if 5*p.bit_count() >= 4*n)


@dataclass
class Sample:
    bits: dict
    patches: list
    hit_mask: int
    area: int
    seconds: float


def sample(windows, layer, src, size, masks, boxes, areas, blank):
    mask = raster(windows, layer, src, size)
    bits = {k: pack(mask[m]) for k, m in masks.items()}
    if blank:
        bits['blank'] = pack(mask)
    patches = [pack(mask[y:b, x:r]) for x, y, r, b in boxes[target(layer)]]
    return Sample(bits, patches, hits(patches, areas[target(layer)]), int(np.count_nonzero(mask)),
                  sum(win['seconds'] for win in windows))


def page_row(info, layer, s, baseline, counts, areas):
    k = target(layer)
    row = dict(info, layer=layer, target=k, seconds=s.seconds if s else None,
               area_covered=s.area if s else None, area_rate=s.area/info['page_px'] if s else None)
    for name in (*CLASSES, 'blank'):
        n = counts.get(name, 0)
        covered = s.bits[name].bit_count() if n and s else None
        row[name + '_px'] = n
        row[name + '_covered'] = covered
        row[name + '_rate'] = ratio(covered, n) if s else None
    n = len(areas[k])
    hit = s.hit_mask.bit_count() if s and n else None
    row.update(patches=n, hits=hit, hit_rate=ratio(hit, n) if s else None,
               default_covered=None, recovered_px=None, lost_px=None,
               default_hits=None, recovered_hits=None, lost_hits=None)
    if s and baseline and n:
        a, b = s.bits[k], baseline.bits[k]
        row.update(default_covered=b.bit_count(), recovered_px=(a & ~b).bit_count(), lost_px=(b & ~a).bit_count(),
                   default_hits=baseline.hit_mask.bit_count(), recovered_hits=(s.hit_mask & ~baseline.hit_mask).bit_count(),
                   lost_hits=(baseline.hit_mask & ~s.hit_mask).bit_count())
    return row


def score_page(root, page, p, sources, edge, pairs):
    src = p['size']
    size = tuple(round(x * edge / max(src)) for x in src)
    boxes, masks = references(page, sources, size)
    counts = {k: int(m.sum()) for k, m in masks.items()}
    areas = {k: [(r-x)*(b-y) for x, y, r, b in rects] for k, rects in boxes.items()}
    blank = p['category'] == 'blank'
    if blank:
        counts['blank'] = math.prod(size)
    default = 'H3b' if page in SPLIT else 'H1a'
    arms = p['arms']
    rows, samples, baselines = [], {}, {}
    complete = 0
    # Evaluate the default first, using the same file snapshot as the Eynollah arms.
    for model in sorted(MODELS, key=lambda m: m != 'eynollah'):
        layers = [k for k, models in LAYERS.items() if model in models]
        names = list(WINDOWS)
        if model == 'eynollah' and default == 'H3b':
            names.insert(0, default)
        wanted = {key for arm in names for key in arms.get(arm, [])}
        data, bad = predictions(root / model / f'{page}.json', wanted, src)
        for arm in names:
            ids = arms.get(arm, [])
            need = WINDOWS.get(arm, 2)
            have = sum(key in data for key in ids)
            if len(set(ids)) != need or len(ids) != need:
                status = 'incomplete plan'
            elif bad.intersection(ids):
                status = 'invalid'
            else:
                status = 'complete' if have == need else 'partial' if have else 'missing'
            if status == 'complete':
                windows = [data[key] for key in ids]
                for layer in layers:
                    s = sample(windows, layer, src, size, masks, boxes, areas, blank)
                    if model == 'eynollah' and arm == default:
                        baselines[layer] = s
                    if arm in WINDOWS:
                        samples[model, arm, layer] = s
            if arm not in WINDOWS:
                continue
            complete += status == 'complete'
            info = dict(page=page, category=p['category'], model=model, arm=arm, status=status,
                        windows=need, present=have, page_px=math.prod(size), default_arm=default,
                        default_available=bool(baselines))
            for layer in layers:
                base = baselines.get('line' if layer == 'line' else 'text') if layer != 'picture' else None
                rows.append(page_row(info, layer, samples.get((model, arm, layer)), base, counts, areas))
    for (layer, ma, aa, mb, ab), totals in pairs.items():
        a, b = samples.get((ma, aa, layer)), samples.get((mb, ab, layer))
        if a and b:
            add_pair(totals, layer, a, b, counts, areas[layer])
    meta = dict(category=p['category'], raster=size, boxes=boxes, pixels=counts, default_arm=default,
                default_available=bool(baselines), complete=complete)
    return rows, meta


def coverage(out, key, rows, num, den):
    subset = [r for r in rows if r[den]]
    n = sum(r[den] for r in subset)
    covered = sum(r[num] for r in subset)
    out[key + '_pages'] = len(subset)
    out[key + '_px'] = n
    out[key + '_covered'] = covered
    out[key + '_macro'] = mean(r[num]/r[den] for r in subset) if subset else None
    out[key + '_pooled'] = ratio(covered, n)


def aggregate(rows):
    first = rows[0]
    ok = [r for r in rows if r['status'] == 'complete']
    times = [r['seconds'] for r in ok]
    out = {k: first[k] for k in ('model', 'arm', 'layer', 'target', 'windows')}
    out.update(expected_pages=len(rows), pages=len(ok), excluded=len(rows)-len(ok),
               seconds=sum(times) if times else None, seconds_per_page=mean(times) if times else None,
               median_seconds=median(times) if times else None)
    for name in (*CLASSES, 'blank'):
        coverage(out, name, ok, name + '_covered', name + '_px')
    coverage(out, 'area', ok, 'area_covered', 'page_px')
    labelled = [r for r in ok if r['patches']]
    n, hit = sum(r['patches'] for r in labelled), sum(r['hits'] for r in labelled)
    out.update(patches=n, hits=hit, hit_pooled=ratio(hit, n),
               hit_macro=mean(r['hit_rate'] for r in labelled) if n else None)
    paired = [r for r in labelled if r['default_covered'] is not None]
    den = first['target'] + '_px'
    out.update(paired_pages=len(paired), paired_px=sum(r[den] for r in paired),
               paired_patches=sum(r['patches'] for r in paired))
    for name, key in [('default', 'default_covered'), ('recovered', 'recovered_px'), ('lost', 'lost_px')]:
        out[name + '_px'] = sum(r[key] for r in paired)
        out[name + '_macro'] = mean(r[key]/r[den] for r in paired) if paired else None
        out[name + '_pooled'] = ratio(out[name + '_px'], out['paired_px'])
        out[name + '_hits'] = sum(r[name + '_hits'] for r in paired)
    return out


def add_pair(t, layer, a, b, counts, areas):
    t['pages'] += 1
    t['seconds'] += a.seconds + b.seconds
    for k, n in counts.items():
        union = (a.bits[k] | b.bits[k]).bit_count()
        t[k + '_pages'] += 1
        t[k + '_px'] += n
        t[k + '_covered'] += union
        t[k + '_sum'] += union / n
        if k == layer:
            for side, s in [('a', a), ('b', b)]:
                covered = s.bits[k].bit_count()
                t[side + '_covered'] += covered
                t[side + '_sum'] += covered / n
                t[side + '_hits'] += s.hit_mask.bit_count()
            t['patches'] += len(areas)
            t['either_hits'] += (a.hit_mask | b.hit_mask).bit_count()
            t['union_hits'] += hits([x | y for x, y in zip(a.patches, b.patches)], areas).bit_count()


def complement(key, t, best):
    layer, ma, aa, mb, ab = key
    out = dict(layer=layer, model_a=ma, arm_a=aa, model_b=mb, arm_b=ab,
               best_arms=best.get((layer, ma)) == aa and best.get((layer, mb)) == ab,
               pages=t['pages'], seconds_per_page=ratio(t['seconds'], t['pages']))
    for k in (*CLASSES, 'blank'):
        for suffix in ('_pages', '_px', '_covered'):
            out[k + suffix] = t[k + suffix]
        out[k + '_macro'] = ratio(t[k + '_sum'], t[k + '_pages'])
        out[k + '_pooled'] = ratio(t[k + '_covered'], t[k + '_px'])
    for k in ('patches', 'a_hits', 'b_hits', 'either_hits', 'union_hits'):
        out[k] = t[k]
    for mode in ('macro', 'pooled'):
        for side in ('a', 'b'):
            out[side + '_' + mode] = (ratio(t[side + '_sum'], t[layer + '_pages']) if mode == 'macro'
                                      else ratio(t[side + '_covered'], t[layer + '_px']))
        a, b, u = out['a_' + mode], out['b_' + mode], out[layer + '_' + mode]
        out['a_only_' + mode] = u-b if u is not None else None
        out['b_only_' + mode] = u-a if u is not None else None
        out['both_' + mode] = max(0, a+b-u) if u is not None else None
        out['gain_' + mode] = u-max(a, b) if u is not None else None
    return out


def generate(root, selected, edge):
    pages, sources = inputs(root, selected)
    pairs = {(layer, ma, aa, mb, ab): Counter() for layer in ('text', 'picture')
             for ma, mb in combinations(LAYERS[layer], 2) for aa, ab in product(WINDOWS, repeat=2)}
    grouped, inventory = defaultdict(list), {}
    for page, p in pages.items():
        rows, inventory[page] = score_page(root, page, p, sources, edge, pairs)
        for r in rows:
            grouped[r['layer'], r['model'], r['arm']].append(r)
    metrics, best = [], {}
    eligible = {k: sum(k in p['pixels'] for p in inventory.values()) for k in (*CLASSES, 'blank')}
    for layer, models in LAYERS.items():
        for model in models:
            results = [aggregate(grouped[layer, model, arm]) for arm in WINDOWS]
            metrics.extend(results)
            if layer in ('text', 'picture') and eligible[layer]:
                full = [r for r in results if r[layer + '_pages'] == eligible[layer]]
                if full:
                    best[layer, model] = max(full, key=lambda r: r[layer + '_macro'])['arm']
    unlabelled = [page for page, p in inventory.items() if p['category'] != 'blank'
                  and not any(p['boxes'][k] for k in ('text', 'picture', 'pattern'))]
    partial = (len(pages) != 40 or 'h_reference.json' not in sources or bool(unlabelled) or not eligible['paper']
               or any(r['excluded'] for r in metrics) or not all(p['default_available'] for p in inventory.values()))
    return dict(long_edge=edge, references=list(sources), inventory=inventory, eligible=eligible,
                partial=partial, unlabelled=unlabelled,
                arms=WINDOWS, layers=LAYERS, best={f'{k}:{m}': arm for (k, m), arm in best.items()},
                metrics=metrics, pages=[row for group in grouped.values() for row in group],
                complement=[complement(k, t, best) for k, t in pairs.items()])


def save(out, data):
    html = report(data)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('metrics', 'pages', 'complement'):
        rows = data[name]
        fields = list(rows[0])
        tmp = out / f'{name}.tsv.tmp'
        with tmp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fields, delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / f'{name}.tsv')
    for name, value in [('metrics.json', json.dumps(data, allow_nan=False, separators=(',', ':'))), ('metrics.html', html)]:
        tmp = out / (name + '.tmp')
        tmp.write_text(value, encoding='utf-8')
        tmp.replace(out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=ROOT, help='plan.json and cached worker directories')
    parser.add_argument('--out', type=Path, help='report directory (default: --root, or --root/check with --pages)')
    parser.add_argument('--pages', nargs='+', help='development page stems (default: all 40)')
    parser.add_argument('--long-edge', type=int, default=1200, help='page raster long side in pixels (default: 1200)')
    args = parser.parse_args()
    if args.long_edge <= 0:
        parser.error('Expected a positive long edge')
    data = generate(args.root, args.pages, args.long_edge)
    out = args.out or (args.root / 'check' if args.pages else args.root)
    save(out, data)
    complete = sum(p['complete'] for p in data['inventory'].values())
    n = len(data['inventory'])
    print(f"{out / 'metrics.html'} · {n}/40 development pages · {complete}/{n*len(MODELS)*len(WINDOWS)} complete cells")
    print('Reference pages:', data['eligible'], 'from', ', '.join(data['references']))
    if data['partial']:
        print(f"Partial snapshot; {len(data['unlabelled'])} nonblank pages without content patches. Best arms are provisional.")


if __name__ == '__main__':
    main()
