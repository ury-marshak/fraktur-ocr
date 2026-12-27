"""N4: manually located line bands. Compare recognitions, never replace OCR."""
import csv
import json
from functools import partial
from html import escape
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance

from fraktur_ocr.pipeline import eynollah
from fraktur_ocr.recognition.mlx_eynollah import Eynollah
from fraktur_ocr.review import normalize
from .screen import OUT, page

ARMS = ('stored', 'band', 'stretch', 'contrast', 'both')


def band(scan, key, i, stretch):
    # Endpoints measured on the native page, not estimated from predictions.
    if key == 28:
        start = 2499
        end = np.interp(i, [86, 97, 106, 112], [2736, 2732, 2727, 2722])
        mid = 2266 + (i-86)*26.79
        rise, half = -3, 13
    elif i < 40:
        start, end = 95-(i-30)*.6, 580-(i-30)*.7
        mid = 1366 + (i-30)*31.5
        rise, half = 13, 15
    else:
        start, end = 74-(i-40)*.7, 610-(i-40)*1.2
        mid = 2234 + (i-40)*31.45
        rise, half = 14, 15
    x = np.arange(round(end-start), dtype='f')
    if stretch:
        # Magnify progressively over the outer 90 px; keep the same field of view.
        depth = x if key == 57 else x[-1]-x
        expanded = x + (-1 if key == 57 else 1)*45*np.maximum(0, 1-depth/90)**2
        x = np.interp(np.linspace(expanded[0], expanded[-1], round(np.ptp(expanded))+1), expanded, x)
    xx, yy = np.meshgrid(x, np.arange(-half, half+1))
    yy = yy + mid + rise*xx/(end-start)
    return cv2.remap(scan, (xx+start).astype('f'), yy.astype('f'), cv2.INTER_CUBIC)


def contrast(scan):
    # Local levels on native pixels before remapping. Keep a floor on the span.
    src = scan.astype('f')
    kernel = np.ones((27, 11), 'B')
    low, high = [cv2.GaussianBlur(op(src, kernel), (0,0), 3) for op in (cv2.erode, cv2.dilate)]
    return np.clip(245-215*(high-src)/np.maximum(high-low, 55), 0, 255).astype('B')


def score(ref, text):
    # Free suffix, not a free prefix: missing first letters must cost edits.
    ref, text = normalize(ref), normalize(text)
    return min(distance(ref, text[:n]) for n in range(min(len(text), 2*len(ref))+1))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with Path('tmp/corpus60/manifest.tsv').open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    with Path(__file__).with_name('refs.tsv').open() as f:
        refs = list(csv.DictReader(f, delimiter='\t'))
    inputs, labels, results = [], [], []
    for key in (28,57):
        row = rows[key-1]
        data, _ = page(key, row)
        with Image.open(Path('tmp/corpus60')/row['file']) as im:
            gray = np.asarray(im.convert('L'))
        levels = contrast(gray)
        for ref in refs:
            if int(ref['page']) != key:
                continue
            i = int(ref['id'])
            line = data['lines'][i]
            assert line['id'] == i
            x,y,r,b = line['box']
            context = gray[max(0,y-25):b+25, max(0,x-70):r+100]
            Image.fromarray(context).save(OUT/f'{key}-{i}-context.png')
            result = dict(page=key, id=i, ref=ref['visible_prefix'], stored=line['raw']['eynollah'])
            results.append(result)
            for arm in ARMS[1:]:
                raw = band(levels if arm in ('contrast','both') else gray, key, i, arm in ('stretch','both'))
                Image.fromarray(raw).save(OUT/f'{key}-{i}-{arm}.png')
                inputs.append((0, None, Image.fromarray(raw), raw))
                labels.append((result, arm))
    model = Eynollah(mx.float32)
    for (result, arm), (text, _) in zip(labels, eynollah(inputs, partial(model.predict, signals=True)), strict=True):
        result[arm] = text
    (OUT/'readings.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    report(results)


def report(results):
    html = ['''<!doctype html><meta charset=utf-8><title>N4 · Binding review</title>
    <style>body{max-width:1050px;margin:2em auto;background:#f5f2eb;color:#163739;font:16px system-ui}section{padding:1em 2em;background:white;margin:1em 0}img{display:block;max-width:100%;margin:5px 0}b{color:#8d4223}p{font:20px Georgia}small{font:14px system-ui;color:#526464}</style>
    <h1>N4 · Reading into the binding</h1>Only the marked prefix is scored. A zero does not certify the rest of a line. Stored = original Eynollah; band = manually located strip. Experimental alternatives only.
    <p>Jump to <a href="#28-110">recovered number</a> · <a href="#28-112">clipped ending</a> · <a href="#57-31">glare</a> · <a href="#57-49">stretch regression</a></p>''']
    for key in (28,57):
        group = [r for r in results if r['page']==key]
        html.append(f'<h2>Page {key} · {len(group)} prefixes</h2>')
        for arm in ARMS:
            scores = [score(r['ref'], r[arm]) for r in group]
            summary = f'{arm}: {sum(scores)} edits, {scores.count(0)} exact'
            print(key, summary)
            html.append(f'<div>{summary}</div>')
        for r in group:
            name = f'{key}-{r["id"]}'
            html.append(f'<section id="{name}"><b>#{r["id"]} · {escape(r["ref"])}</b>'
                        f'<img src="{name}-context.png" alt="Native context, target centered vertically">')
            for arm in ARMS:
                html.append(f'<p><small>{arm} · {score(r["ref"], r[arm])} edits</small><br>')
                if arm != 'stored':
                    html.append(f'<img src="{key}-{r["id"]}-{arm}.png">')
                html.append(escape(r[arm])+'</p>')
            html.append('</section>')
    (OUT/'index.html').write_text('\n'.join(html))


if __name__ == '__main__':
    main()
