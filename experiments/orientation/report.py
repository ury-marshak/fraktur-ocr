"""Compare existing visual references with overlapping full-page detections."""
import json
from html import escape
from pathlib import Path

from PIL import Image

from fraktur_ocr.review import normalize
from .pilot import OUT, native_box

MIXED = Path('experiments/mixed')
UPRIGHT = {'39': 90, '9': 270}


def overlap(a, b):
    x, y, r, bottom = a
    u, v, s, t = b
    return max(0, min(r, s)-max(x, u))*max(0, min(bottom, t)-max(y, v))/((r-x)*(bottom-y))


def show(page, anchor, ref):
    lines = page['lines']
    if not lines:
        return '<td>No detection</td>'
    best = max(lines, key=lambda l: overlap(anchor, l['box']))
    fraction = overlap(anchor, best['box'])
    if not fraction:
        return '<td>No overlap</td>'
    parts = [f'<td><small>#{best["id"]} · {fraction:.0%} of rectangle</small>']
    for reader in ('eynollah', 'german_print'):
        text = best['raw'][reader]
        exact = normalize(ref) in normalize(text)
        parts.append(f'<p>{reader} {"✓" if exact else ""}<br>{escape(text)}</p>')
    return ''.join(parts) + '</td>'


def main():
    refs = dict(l.split(' ', 1) for l in (MIXED/'reference.txt').read_text().splitlines() if l.strip())
    boxes = json.loads((MIXED/'boxes.json').read_text())
    html = ['''<!doctype html><meta charset=utf-8><title>N2 · Orientation</title>
    <style>body{max-width:1100px;margin:3em auto;padding:0 1em;font:16px system-ui;background:#f4f2ed;color:#193d40}
    table{width:100%;background:white;border-collapse:collapse}th,td{text-align:left;padding:12px;border-bottom:1px solid #ccc;vertical-align:top}
    img{max-width:100%}a{color:teal}td p{font:18px Georgia}small{color:#586874}</style>
    <h1>N2 · Orientation before detection</h1>Development scans only. Angles counterclockwise. Click an angle for all line crops.
    Each reference shows the single detection with greatest area overlap, even if tiny. ✓ = normalized reference found inside that reading. Conflicts are not error counts.''']
    for key, angle in UPRIGHT.items():
        root = OUT/key
        pages = {a:json.loads((root/str(a)/'native.json').read_text()) for a in range(0,360,90)}
        html.append(f'<h2>{Path(pages[0]["source"]).stem}</h2><table><tr><th>Turn<th>Lines<th>Conflicts<th>Agreements ≥10 letters</tr>')
        for a,p in pages.items():
            rows = p['lines']
            conflicts = sum(l['conflict'] for l in rows)
            long = sum(not l['conflict'] and sum(c.isalpha() for c in l['raw']['eynollah']) >= 10 for l in rows)
            print(key, a, len(rows), conflicts, long)
            html.append(f'<tr><td><a href="{key}/{a}/review.html">{a}°</a><td>{len(rows)}<td>{conflicts}<td>{long}</tr>')
        html.append('</table>')
        with Image.open(root/str(angle)/'input.png') as image:
            for name, box in boxes.items():
                if not name.startswith(key+'.'):
                    continue
                anchor = native_box(box, pages[0]['size'], angle//90)
                image.crop(box).save(OUT/f'{name}.png')
                html.append(f'<h3>{name} · {escape(refs[name])}</h3><img src="{name}.png"><table style="table-layout:fixed"><tr><th>Stored orientation<th>Upright · {angle}°</tr><tr>')
                html.extend(show(pages[a], anchor, refs[name]) for a in (0, angle))
                html.append('</tr></table>')
    (OUT/'index.html').write_text('\n'.join(html))


if __name__ == '__main__':
    main()
