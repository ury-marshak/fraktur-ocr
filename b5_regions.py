"""B5: conventional OCRopus-style page regions from Kraken line seeds."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from kraken import pageseg

OUT = Path('tmp/expB/B5')
WIDTH = 2000


def detect_lines(gray):
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 35, 24)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    x, y, w, h, area = stats.T
    # Estimate x-height from the mode of plausible small print components.
    sample = h[(w >= 4) & (w < 40) & (area > 16)]
    scale = int(np.bincount(sample, minlength=17)[8:17].argmax()) + 8
    keep = ((area >= 5) & (h <= 2.3 * scale) & (w <= 7 * scale)
            & (x > scale) & (x + w < WIDTH - scale))
    clean = keep[labels].astype(np.uint8)
    glyphs = ((h >= .65 * scale) & (h <= 1.9 * scale) & (w >= 2)
              & (w < 4 * scale) & (area >= 10))[labels]
    del labels

    # Local gutters, not full-height cuts: columns wrap around illustrations.
    occupied = cv2.dilate(clean, np.ones((5 * scale, scale), np.uint8))
    bottom, top, _ = pageseg.compute_gradmaps(clean, scale)
    seeds = pageseg.compute_line_seeds(clean, bottom, top, 1 - occupied, scale)
    # Assign whole components, not individual pixels, to the gradient seeds.
    groups = defaultdict(list)
    for i in np.flatnonzero(keep):
        s = seeds[y[i] + h[i] // 2, x[i] + w[i] // 2]
        if s:
            groups[s].append(i)

    lines = []
    for ids in groups.values():
        ids = np.array(ids)
        ids = ids[np.argsort(x[ids])]
        right = np.maximum.accumulate(x[ids] + w[ids])
        cuts = np.flatnonzero(x[ids[1:]] - right[:-1] > 2 * scale) + 1
        for part in np.split(ids, cuts):
            # Reject texture without enough type-sized, baseline-aligned glyphs.
            chars = part[(h[part] >= .65 * scale) & (w[part] >= 2)]
            if len(chars) < 2:
                continue
            base = y[chars] + h[chars]
            baseline = int(np.median(base))
            aligned = chars[abs(base - baseline) <= .45 * scale]
            if len(aligned) < .7 * len(chars):
                continue
            left, end = int(x[part].min()), int((x[part] + w[part]).max())
            if w[aligned].sum() < .38 * (end - left):
                continue
            lines.append((left, baseline, end))

    # Rejoin pieces split by wide word spaces, but never across a gutter.
    merged = []
    for left, base, end in sorted(lines):
        for j in range(len(merged) - 1, -1, -1):
            a, b, c = merged[j]
            if abs(base - b) > .55 * scale or not -scale < left - c < 3.5 * scale:
                continue
            if left - c > scale and not occupied[b, c:left].all():
                continue
            merged[j] = (a, b if c - a > end - left else base, max(c, end))
            break
        else:
            merged.append((left, base, end))

    # Regular fabric patterns can produce plausible seeds. Require most ink
    # to belong to glyph-sized components, with a trough between rows.
    accepted = []
    for left, base, end in merged:
        if end - left < 4 * scale:
            continue
        band = np.s_[max(0, base - round(1.3 * scale)):base + round(.35 * scale), left:end]
        if glyphs[band].sum() < .7 * ink[band].sum():
            continue
        below = ink[base + 2:base + round(.5 * scale), left:end]
        if below.size and below.mean() > .23:
            continue
        accepted.append((left, base, end))
    return scale, sorted(accepted, key=lambda line: line[1])


def group_lines(lines, scale):
    """Extend a column along overlapping baselines at approximately one pitch."""
    blocks = []
    for left, base, end in lines:
        best, score = None, 0
        for block in blocks:
            a, b, c = block[-1]
            dy = (base - b) / scale
            if not 1.05 <= dy <= 3.9:
                continue
            overlap = min(end, c) - max(left, a)
            if overlap < .52 * min(end - left, c - a):
                continue
            edge = min(abs(left - a), abs(end - c)) / scale
            similarity = overlap / max(end - left, c - a)
            if similarity < .55 and edge > 4:
                continue
            value = similarity + .5 / (1 + edge) - .32 * abs(dy - 1.75)
            if value > score:
                best, score = block, value
        if best is None:
            best = []
            blocks.append(best)
        best.append((left, base, end))
    return [block for block in blocks
            if len(block) >= 3 or max(r - l for l, _, r in block) >= 10 * scale]


def regions(gray):
    scale, lines = detect_lines(gray)
    blocks = group_lines(lines, scale)
    boxes = []
    for i, block in enumerate(blocks):
        bbox = (min(l for l, _, _ in block), block[0][1] - scale,
                max(r for _, _, r in block), block[-1][1])
        boxes.append(pageseg.BBoxLine(id=str(i), bbox=bbox))
    mask = np.zeros(gray.shape, np.uint16)
    for label, idx in enumerate(pageseg.reading_order(boxes), 1):
        block = blocks[idx]
        # Fill stepped bands rather than including the art inside a bounding box.
        for i, (left, base, end) in enumerate(block):
            top, bottom = base - round(1.6 * scale), base + round(.6 * scale)
            if i:
                a, b, c = block[i - 1]
                top = (b + base - scale) // 2
                if i + 1 < len(block):
                    # Recover short or broken lines within a justified column.
                    left = min(left, max(a, block[i + 1][0]))
                    end = max(end, min(c, block[i + 1][2]))
            if i + 1 < len(block):
                bottom = (base + block[i + 1][1] - scale) // 2
            mask[max(0, top):bottom, max(0, left - scale):end + scale] = label
    # Compact IDs if overlapping bands completely covered a small fragment.
    ids = np.unique(mask)
    lut = np.zeros(len(blocks) + 1, np.uint16)
    lut[ids] = np.arange(len(ids))
    return lut[mask]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path('tmp/heldout').glob('[0-9][0-9][0-9][0-9]*-levels.png')):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        size = (WIDTH, round(gray.shape[0] * WIDTH / gray.shape[1]))
        # Work on the target grid; labels never undergo grayscale resampling.
        mask = regions(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))
        target = OUT / (path.name[:4] + '.png')
        if not cv2.imwrite(str(target), cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)):
            raise OSError(target)
        print(target, mask.shape, mask.max(), round(np.mean(mask > 0), 3), flush=True)


if __name__ == '__main__':
    main()
