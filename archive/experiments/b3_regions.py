"""B3: Eynollah-inspired contour reconstruction and geometric reading order."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path('tmp/expB')
OUT = ROOT / 'B3'


def kernel(w, h):
    return np.ones((h, w), np.uint8)


def regions(main, lines):
    # Remove thin bridges, retaining the outlines of irregular text wraps.
    main = cv2.morphologyEx(main, cv2.MORPH_OPEN, kernel(13, 7))
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    layout = np.zeros_like(main)
    for c in contours:
        if cv2.contourArea(c) >= main.size * 1e-4:
            cv2.drawContours(layout, [c], -1, 1, -1)

    # Only count horizontal line evidence, not small patches on illustrations.
    strokes = cv2.morphologyEx(lines, cv2.MORPH_OPEN, kernel(23, 3))
    support = strokes & layout
    # Break false connections across blank gutters and inter-block whitespace.
    nearby = cv2.dilate(support, kernel(15, 33))
    blocks = cv2.morphologyEx(layout & nearby, cv2.MORPH_OPEN, kernel(17, 9))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blocks)
    counts = np.bincount(labels[support != 0], minlength=n)
    # Dense hatching can fool both networks. Its repeated marks are much
    # thinner than the page's typical line components at the common scale.
    line_stats = cv2.connectedComponentsWithStats(lines)[2][1:]
    x, y, w, line_heights, _ = line_stats[line_stats[:, 2] > 30].T
    owners = labels[y + line_heights // 2, x + w // 2]
    min_height = min(16, .8 * np.median(line_heights)) if line_heights.size else 0
    boxes = {}
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if w < 38 or h < 9 or area < main.size * 1e-4:
            continue
        if counts[i] < max(300, .12 * area):
            continue
        heights = line_heights[owners == i]
        if heights.size >= 3 and np.median(heights) < min_height:
            continue
        if x + w / 2 < 45 or x + w / 2 > main.shape[1] - 45:
            continue
        boxes[i] = (x, y, x + w, y + h)
    lut = np.zeros(n, np.uint16)
    for rank, i in enumerate(reading_order(boxes), 1):
        lut[i] = rank
    result = lut[labels]
    # Restore small contour margins without overwriting adjacent regions.
    expanded = cv2.dilate(result, kernel(9, 7))
    return np.where(result, result, expanded)


def reading_order(boxes):
    """Recursive column boxes, then horizontal bands; tolerate edge jitter."""
    if len(boxes) <= 1:
        return list(boxes)
    # A narrow horizontal gap may simply be a paragraph break shared by
    # two columns. Do not let it force row-major order across the page.
    for axis, min_gap in [(0, -12), (1, 28)]:
        ids = sorted(boxes, key=lambda i: boxes[i][axis])
        edge = boxes[ids[0]][axis + 2]
        gaps = []
        for k, i in enumerate(ids[1:], 1):
            gap = boxes[i][axis] - edge
            if gap >= min_gap:
                gaps.append((gap, k))
            edge = max(edge, boxes[i][axis + 2])
        if gaps:
            _, k = max(gaps)
            return [i for group in (ids[:k], ids[k:])
                    for i in reading_order({j: boxes[j] for j in group})]
    # Interlocking outlines: read the leftmost unobstructed block first.
    free = [i for i, (x, y, r, b) in boxes.items()
            if not any(t < y - 12 and min(r, right) - max(x, left) > 24
                       for left, t, right, _ in boxes.values())]
    first = min(free, key=lambda i: boxes[i][:2])
    return [first] + reading_order({i: box for i, box in boxes.items() if i != first})


def run(page):
    year = page.name[:4]
    with Image.open(page) as im:
        size = (2000, round(im.height * 2000 / im.width))
    masks = []
    for name in ('main', 'lines'):
        path = ROOT / year / f'{name}.png'
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        masks.append(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) // 255)
    result = regions(*masks)
    assert result.dtype == np.uint16 and result.shape == size[::-1] and result.max()
    if not cv2.imwrite(str(OUT / f'{year}.png'), result):
        raise OSError(year)
    print(year, result.shape, result.max(), 'regions', round(np.mean(result > 0), 3))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for page in sorted(Path('tmp/heldout').glob('[0-9][0-9][0-9][0-9]*-levels.png')):
        run(page)
