"""Phase I: audit simple recovery on nonpattern validation pages only."""
import csv
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from fraktur_ocr import pipeline
from fraktur_ocr.layout import recovery

CORPUS = Path('tmp/corpus60')
OUT = Path('tmp/I')


def table(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def signature(line):
    region, box, *images = line
    return (region, tuple(box), *((a.shape, a.dtype, sha256(a.tobytes()).digest())
                                  for a in map(np.asarray, images)))


def audit(source, layout):
    # Capture the actual full-page pass before merge, including both OCR inputs.
    baseline = []
    merge = recovery.merge

    def capture(base, *args, **kwargs):
        baseline.extend(map(signature, base))
        return merge(base, *args, **kwargs)

    with patch.object(recovery, 'merge', capture):
        lines = list(pipeline.segment(source, layout, 'simple'))
    ids = {row[0] for row in baseline}
    kept = [signature(line) for line in lines if line[0] in ids]
    added = [line for line in lines if line[0] not in ids]
    if not baseline or kept != baseline:
        raise ValueError(f'{source}: empty or changed baseline')
    return len(baseline), added


def sheets(items):
    for start in range(0, len(items), 32):
        group = items[start:start + 32]
        board = Image.new('RGB', (1400, 100 * ((len(group) + 1) // 2)), 'white')
        draw = ImageDraw.Draw(board)
        for j, (label, tile) in enumerate(group):
            x, y = j % 2 * 700, j // 2 * 100
            draw.text((x + 4, y), label, fill='navy')
            tile.thumbnail((690, 80))
            board.paste(tile, (x + 4, y + 16))
        board.save(OUT / f'additions-{start // 32 + 1:02}.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (CORPUS / 'validation.tsv').open() as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t')
                if r['split'] == 'validation' and r['category'] != 'pattern']
    assert len(rows) == len({r['file'] for r in rows}) == 16
    layout = pipeline.load_layout('mlx-fused')
    pages, candidates, items = [], [], []
    for row in rows:
        source = CORPUS / row['file']
        n, added = audit(source, layout)
        page = source.stem
        pages.append(dict(page=page, category=row['category'], baseline=n, preserved=n,
                          simple=n + len(added), added=len(added)))
        print(pages[-1], flush=True)
        for region, box, enhanced, raw in added:
            key = f'I{len(items) + 1:03}'
            coords = ','.join(map(str, box))
            candidates.append(dict(id=key, page=page, region=region, box=coords))
            items.append((f'{key}   {page}   {coords}', Image.fromarray(raw)))
    table('pages.tsv', pages)
    if candidates:
        table('candidates.tsv', candidates)
        sheets(items)
    print('Baseline:', sum(p['baseline'] for p in pages), 'Added:', len(items))


if __name__ == '__main__':
    main()
