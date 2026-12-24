"""CPU-only G0–G4. Run from the project root after (or during) cache creation.

Boxes are half-open, in original page pixels. Neural areas/support counts are
at mask resolution; ink and coverage counts are at original resolution.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from fraktur_ocr.layout.crops import components, crop
from fraktur_ocr.layout.regions import regions, kernel

ROOT = Path('tmp/segG')


def observed(fn, *args):
    """Read production intermediates at return, without replacing any operations."""
    state = {}

    def capture(frame, event, value):
        if event == 'return' and frame.f_code is fn.__code__:
            state.update(frame.f_locals)

    previous = sys.getprofile()
    try:
        sys.setprofile(capture)
        result = fn(*args)
    finally:
        sys.setprofile(previous)
    return result, state


def mark_crop(covered, state):
    # For each source pixel, test whether its deskewed position survives trim.
    l, t, u, v = (state[k] for k in ('l', 't', 'u', 'v'))
    trim = np.zeros((v-t, u-l), np.uint8)
    trim[state['top']:state['bot'], state['left']:state['right']] = 1
    slope = state['slope']
    if slope:
        matrix = np.float32([[1, 0, 0], [-slope, 1, slope*(u-l)/2]])
        trim = cv2.warpAffine(trim, matrix, (u-l, v-t),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    trim[state['outside']] = 0
    covered[t:v, l:u] |= trim


def bounds(row):
    x, y, w, h = map(int, row[:4])
    return x, y, x+w, y+h


def region_rejections(state, size, width):
    for i, contour in enumerate(state['contours']):
        area = cv2.contourArea(contour)
        if area < size*1e-4:
            yield bounds(cv2.boundingRect(contour)), 'contour_area', dict(contour=i, area=area)
    for i, row in enumerate(state['stats'][1:], 1):
        if state['lut'][i]:
            continue
        x, _, w, h, area = map(int, row)
        support = int(state['counts'][i])
        heights = state['line_heights'][state['owners'] == i]
        if w < 38 or h < 9 or area < size*1e-4:
            reason = 'region_size'
        elif support < max(300, .12*area):
            reason = 'region_support'
        elif heights.size >= 3 and np.median(heights) < state['min_height']:
            reason = 'region_hatching'
        else:
            assert x+w/2 < 45 or x+w/2 > width-45
            reason = 'region_edge'
        yield bounds(row), reason, dict(component=i, area=area, support=support)


def spacing_gaps(rows):
    """Estimate pitch from nearby vertically consecutive lines in the same region."""
    for boxes in rows.values():
        ordered = sorted(boxes, key=lambda b: b[1]+b[3])
        pairs = []
        for i, (l, t, r, b) in enumerate(ordered):
            for x, y, u, v in ordered[i+1:]:
                left, right = max(x, l), min(r, u)
                if right-left < max(40, .45*min(r-l, u-x)):
                    continue
                distance = (y+v-t-b)/2
                if distance >= .6*max(b-t, v-y):
                    pairs.append((left, right, (t+b)/2, distance, b, y))
                    break
        for l, r, center, gap, bottom, top in pairs:
            if top-bottom < 7:
                continue
            nearby = sorted((abs(c-center), d) for x, u, c, d, _, _ in pairs
                            if c != center and min(r, u)-max(l, x) > .3*(r-l))
            if len(nearby) < 3:
                continue
            pitch = float(np.median([d for _, d in nearby[:8]]))
            if not 10 <= pitch <= 70 or not 1.65 <= gap/pitch <= 5.4:
                continue
            steps = round(gap/pitch)
            for j in range(1, steps):
                mid = center + j*gap/steps
                yield (l, max(bottom, round(mid-.45*pitch)), r,
                       min(top, round(mid+.45*pitch))), pitch, gap


def classical(residual, height):
    """Join glyph-sized residual CCs; require a coherent row, not just texture."""
    _, _, stats, centers = cv2.connectedComponentsWithStats(residual)
    x, y, w, h, area = stats.T
    keep = ((h >= max(5, .25*height)) & (h <= 1.6*height) & (w >= 2) &
            (w <= 2*height) & (area >= 10) & (area >= .10*w*h) & (area <= .92*w*h))
    glyphs = stats[keep]
    seeds = np.zeros_like(residual)
    xx, yy = centers[keep].astype(int).T
    seeds[yy, xx] = 1
    joined = cv2.dilate(seeds, kernel(round(1.3*height), round(.32*height)))
    _, groups = cv2.connectedComponents(joined)
    rows = defaultdict(list)
    for group, glyph in zip(groups[yy, xx], glyphs):
        rows[group].append(glyph)
    for row in rows.values():
        if len(row) < 5:
            continue
        x, y, w, h, _ = np.array(row).T
        l, t, r, b = map(int, (x.min(), y.min(), (x+w).max(), (y+h).max()))
        if r-l < max(45, 3*(b-t)) or b-t > 1.8*height:
            continue
        if np.std(y+h/2) > .3*np.median(h) or np.std(h) > .55*np.median(h):
            continue
        yield (l, t, r, b), len(row)


def diagnose(data, side, offset, page, rebuilt, shape):
    gray, main, lines, prob, regionprob, pre = (data[k] for k in
        ('gray', 'main', 'lines', 'prob', 'regionprob', 'pre'))
    assert gray.shape == shape
    stats = page['stats']
    height, width = lines.shape
    sx, sy = gray.shape[1]/width, gray.shape[0]/height

    def full(box):
        l, t, r, b = box
        return [offset+round(l*sx), round(t*sy), offset+round(r*sx), round(b*sy)]

    rejected = []

    def reject(stage, box, reason, **details):
        stats['reject_'+reason] += 1
        page['rejections'].append(dict(stage=stage, side=side, box=full(box),
                                       reason=reason, **details))
        if stage != 'region':
            rejected.append((box, reason))

    # G0: production owns all acceptance, merging, ordering and cropping decisions.
    labels, state = observed(regions, main, lines)
    for box, reason, details in region_rejections(state, lines.size, width):
        reject('region', box, reason, **details)
    del state
    stats['regions'] += int(labels.max())
    for rid in range(1, int(labels.max())+1):
        contours, _ = cv2.findContours((labels == rid).astype('B'), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            points = np.rint(contour[:, 0]*[sx, sy]).astype(int)
            points[:, 0] += offset
            page['regions'].append(points.tolist())

    cc, table, groups = components(lines, labels)
    assigned = {i for _, group in groups for i in group}
    stats['components'] += len(table)-1
    stats['assigned'] += len(assigned)
    stats['groups'] += len(groups)
    stats['suppressed_pixels'] += int(np.count_nonzero(pre & (lines == 0)))
    for i, row in enumerate(table[1:], 1):
        if i in assigned:
            continue
        x, y, w, h, area = map(int, row)
        sl = np.s_[y:y+h, x:x+w]
        votes = int(np.count_nonzero(labels[sl][cc[sl] == i]))
        reason = 'component_size' if w < 16 or h < 5 or area < 100 else 'region_coverage'
        reject('component', bounds(row), reason, component=i, area=area, votes=votes)

    covered = np.zeros_like(gray)
    rows = defaultdict(list)
    heights = []
    for rid, group in groups:
        result, state = observed(crop, gray, cc, table, group)
        if result is None:
            reason = ('crop_ink' if len(state['xx']) < 10 else
                      'crop_height' if state['bot']-state['top'] < 6 else 'crop_aspect')
            boxes = [bounds(table[i]) for i in group]
            x, y, r, b = zip(*boxes)
            reject('crop', (min(x), min(y), max(r), max(b)), reason,
                   components=list(group), region=rid+side*10000, dark=len(state['xx']))
            continue
        mark_crop(covered, state)
        (l, t, r, b), _ = result
        rebuilt.append((rid+side*10000, [offset+l, t, offset+r, b]))
        rows[rid].append((round(l/sx), round(t/sy), round(r/sx), round(b/sy)))
        heights.append((b-t)/sy)
    typical = float(np.clip(np.median(heights), 13, 34)) if heights else 22.

    # G1: local background at original resolution; only downsample after masking.
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 2*round(typical*sy)+1, 22)
    ink[gray > 210] = 0
    residual = ink & (1-covered)
    # Compact overlay only; no extra full-size page images.
    mini = cv2.resize(residual*255, (1000,round(gray.shape[0]*1000/gray.shape[1])), interpolation=cv2.INTER_AREA)
    page['residual'].append(mini)
    stats['ink'] += int(ink.sum())
    stats['covered_pixels'] += int(covered.sum())
    stats['residual_ink'] += int(residual.sum())
    small = cv2.resize(residual*255, (width, height), interpolation=cv2.INTER_AREA)
    small = (small >= 96).astype('B')
    stats['residual_in_regions_2000'] += int(small[labels != 0].sum())
    stats['residual_outside_regions_2000'] += int(small[labels == 0].sum())

    def propose(method, box, reason, **evidence):
        l, t, r, b = box
        if r-l < 26 or b-t < 6 or b-t > 3*typical or r-l < 1.45*(b-t):
            return
        patch = small[t:b, l:r]
        count = int(patch.sum())
        if count < 50 or not .035 <= count/patch.size <= .58:
            return
        if np.count_nonzero(patch.any(axis=0)) < .4*(r-l):
            return
        x, y, u, v = full(box)
        sl = np.s_[y:v, x-offset:u-offset]
        remaining = int(residual[sl].sum())
        if remaining < .65*int(ink[sl].sum()):
            return
        stats[method] += 1
        page['candidates'].append(dict(method=method, box=[x, y, u, v], reason=reason,
            residual=remaining, prob=round(float(prob[t:b, l:r].mean()), 2),
            regionprob=round(float(regionprob[t:b, l:r].mean()), 2), **evidence))

    # G2 is independent of the probability maps and region boundaries.
    for box, n in classical(small, typical):
        propose('G2', box, 'aligned_glyphs', glyphs=n)

    # G3: restrict each predicted missing row to horizontal runs with ink.
    for (l, t, r, b), pitch, gap in spacing_gaps(rows):
        if b-t < 7:
            continue
        active = (small[t:b, l:r].sum(0) >= 2).astype('B')[None, :]
        runs = cv2.morphologyEx(active, cv2.MORPH_CLOSE, kernel(round(pitch), 1))
        for x, _, w, _, _ in cv2.connectedComponentsWithStats(runs)[2][1:]:
            propose('G3', (l+int(x), t, l+int(x+w), b), 'spacing_gap',
                    pitch_px=round(pitch*sy, 2), gap_px=round(gap*sy, 2))

    # G4: retain distinct causes, but don't duplicate rejected CCs in the soft pass.
    for box, reason in rejected:
        propose('G4', box, reason)
    soft = ((pre != 0) | (prob >= 64)) & (lines == 0)
    soft = soft.astype('B') & (cv2.dilate(small, kernel(9, 7)) != 0)
    soft = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, kernel(13, 3))
    _, soft_cc, soft_stats, _ = cv2.connectedComponentsWithStats(soft)
    for i, row in enumerate(soft_stats[1:], 1):
        if row[4] < 90:
            continue
        l, t, r, b = bounds(row)
        sl = np.s_[t:b, l:r]
        own = (soft_cc[sl] == i) & (lines[sl] == 0)
        suppressed = int(np.count_nonzero(pre[sl] & own))
        if suppressed < 50 and np.count_nonzero((prob[sl] >= 90) & own) < 50:
            continue
        propose('G4', (l, t, r, b), 'suppressed' if suppressed >= 50 else 'near_miss',
                suppressed=suppressed)


def run():
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    out = ROOT/'diag'
    out.mkdir(parents=True, exist_ok=True)
    (ROOT/'residual').mkdir(exist_ok=True)
    for src in sorted(Path('tmp/test-samples/bazar').glob('*.jpg')):
        with Image.open(src) as image:
            width, height = image.size
        sides = 1 if width < height else 2
        paths = [ROOT/'cache'/f'{src.stem}-{side}.npz' for side in range(sides)]
        if not all(path.exists() for path in paths):
            print(src.stem, 'cache pending', flush=True)
            continue
        frozen = json.loads((Path('tmp/bazar')/src.stem/'lines.json').read_text())
        expected = [(row['region'], row['box']) for row in frozen['lines']]
        stats = Counter(G2=0, G3=0, G4=0)
        page = dict(residual=[], stats=stats, candidates=[], regions=[], rejections=[])
        rebuilt = []
        for side, path in enumerate(paths):
            with np.load(path) as data:
                offset = side*(width//2)
                shape = (height, (side+1)*width//sides-offset)
                diagnose(data, side, offset, page, rebuilt, shape)
        stats['frozen'] = len(expected)
        stats['reconstructed'] = len(rebuilt)
        stats['box_mismatches'] = abs(len(expected)-len(rebuilt)) + sum(
            a[1] != b[1] for a, b in zip(expected, rebuilt))
        stats['region_mismatches'] = sum(a[0] != b[0] for a, b in zip(expected, rebuilt))
        stats['covered_ink'] = stats['ink']-stats['residual_ink']
        stats['residual_fraction'] = stats['residual_ink']/max(1, stats['ink'])
        residual = np.hstack(page.pop('residual'))
        if not cv2.imwrite(str(ROOT/'residual'/f'{src.stem}.png'),residual):
            raise OSError(src.stem)
        (out/f'{src.stem}.json').write_text(json.dumps(page, allow_nan=False))
        print(src.stem, len(rebuilt), 'lines, mismatches', stats['box_mismatches'],
              stats['region_mismatches'], 'G2/G3/G4', stats['G2'], stats['G3'], stats['G4'],
              flush=True)


if __name__ == '__main__':
    run()
