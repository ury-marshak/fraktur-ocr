"""Conservative add-only line recovery from full-height strips, before OCR."""
from collections import defaultdict

from .regions import reading_order


def windows(width, mode):
    if mode == 'baseline':
        return []
    count, fraction = {'simple': (2, .60), 'quarters': (4, .40)}[mode]
    stride = (1 - fraction) / (count - 1)
    return [(round(i * stride * width), round((i * stride + fraction) * width))
            for i in range(count)]


def duplicate(a, b):
    """Use overlap relative to the shorter axis to catch contained fragments."""
    x, y, r, s = a
    l, t, u, v = b
    return (min(s, v) - max(y, t) >= .55 * min(s - y, v - t) and
            min(r, u) - max(x, l) >= .45 * min(r - x, u - l))


def merge(base, supplements, width, *, gray=None, prefer_strips=False):
    """Ordinary: full page first. Patterns: finer strips first, then full-page gaps."""
    if prefer_strips:
        primary = merge([], supplements, width, gray=gray)
        return merge(primary, [(0, width, base)], width, gray=gray)
    rows = list(base)
    existing = [box for _, box, *_ in rows]
    candidates = []
    for index, (left, right, lines) in enumerate(supplements):
        for region, (x, y, r, b), enhanced, raw in lines:
            x += left
            r += left
            margin = max(3, .25 * (b - y))
            if (left and x - left < margin) or (right < width and right - r < margin):
                continue
            # Reject tiny motifs and solid hatching, not existing baseline lines.
            if gray is not None and (.5 < (r - x) / (b - y) < 2 or
                                     (gray[y:b, x:r] < 156).mean() > .35):
                continue
            candidates.append(((index, region), (x, y, r, b), enhanced, raw))

    # Prefer the intact line over its shorter observations in another strip.
    additions = defaultdict(list)
    for key, box, enhanced, raw in sorted(candidates, key=lambda c: c[1][0] - c[1][2]):
        if any(duplicate(box, prev) for prev in existing):
            continue
        existing.append(box)
        additions[key].append((box, enhanced, raw))
    if not additions:
        return rows

    # Place recovered blocks among existing blocks without reordering baseline lines.
    bounds = {}
    for key, group in additions.items():
        xs, ys, rs, bs = zip(*(line[0] for line in group))
        bounds[key] = (min(xs), min(ys), max(rs), max(bs))
    slots = defaultdict(list)
    start = max((row[0] for row in rows), default=0) + 1
    for rid, key in enumerate(reading_order(bounds), start):
        x, y, r, b = bounds[key]
        related = [i for i, (_, (l, t, u, v), *_) in enumerate(rows)
                   if min(u, r) - max(x, l) > .5 * min(u - l, r - x)]
        for line in sorted(additions[key], key=lambda a: (a[0][1], a[0][0])):
            pos = next((i for i in related if rows[i][1][1] > line[0][1]),
                       related[-1] + 1 if related else len(rows))
            slots[pos].append((rid, *line))
    result = []
    for i, row in enumerate(rows):
        result.extend(slots[i])
        result.append(row)
    return result + slots[len(rows)]
