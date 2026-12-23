"""Run from the project root after sourcing kraken-env.sh. Layout specific to tmp/c.png."""
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import BBoxLine, Segmentation
from kraken.serialization import serialize
from kraken.tasks import RecognitionTaskModel

torch.set_num_threads(2)
out = Path('tmp/kraken')
out.mkdir(exist_ok=True)
source = Path('tmp/c.png')
im = Image.open(source).convert('L')
assert im.size == (510, 990)
# Exclude the ornament and adjacent column without shifting the coordinates.
im.paste(255, (452, 0, 510, 701))
ink = np.asarray(im) < 128
profile = ink[:, 24:].sum(axis=1)
centers, _ = find_peaks(gaussian_filter1d(profile.astype(float), 4), distance=28, height=30)
assert len(centers) == 28, centers
edges = [0]
for a, b in zip(centers, centers[1:]):
    mid = (a + b) // 2
    edges.append(int(min(range(mid-6, mid+7), key=lambda y: (profile[y], abs(y-mid)))))
edges.append(im.height)
lines = []
for i, (top, bottom) in enumerate(zip(edges, edges[1:]), 1):
    xs = np.flatnonzero(ink[top:bottom].sum(axis=0) >= 3)
    left = max(20, int(xs[xs >= 24][0])-2)
    right = min(im.width, int(xs[-1])+3)
    lines.append(BBoxLine(id=f'line_{i}', bbox=(left, top, right, bottom)))
seg = Segmentation(type='bbox', imagename=str(source), text_direction='horizontal-lr', script_detection=False, lines=lines)

def box(node):
    x, y, w, h = (int(node.get(k)) for k in ('HPOS','VPOS','WIDTH','HEIGHT'))
    return [x, y, x+w, y+h]

for name in ('german_print', 'digitue'):
    model = RecognitionTaskModel.load_model(f'models/{name}_best.mlmodel')
    config = model.resolve_config(RecognitionInferenceConfig(num_line_workers=0))
    preds = list(model.predict(im=im, segmentation=seg, config=config))
    assert len(preds) == len(lines)
    xml = serialize(results=replace(seg, lines=preds), image_size=im.size, template='alto')
    (out / f'c-{name}.xml').write_text(xml)
    preview = Image.open(source).convert('RGB')
    draw = ImageDraw.Draw(preview)
    rows = []
    for i, (node, pred) in enumerate(zip(ET.fromstring(xml).findall('.//{*}TextLine'), preds), 1):
        words = [{'text': w.get('CONTENT'), 'bbox': box(w)} for w in node.findall('{*}String')]
        x,y,r,b = box(node)
        # ALTO character peaks can give single digits zero width. Refine
        # JSON word extents using the ink between adjacent word peaks.
        cuts = [x]
        for left_word, right_word in zip(words, words[1:]):
            lo, hi = left_word['bbox'][2], right_word['bbox'][0]
            mid = (lo + hi) // 2
            cuts.append(min(range(lo, hi+1), key=lambda col: (ink[y:b,col].sum(), abs(col-mid))))
        cuts.append(r)
        for word, start, stop in zip(words, cuts, cuts[1:]):
            yy, xx = np.nonzero(ink[y:b, start:stop])
            word['bbox'] = [start+int(xx.min()), y+int(yy.min()), start+int(xx.max())+1, y+int(yy.max())+1]
        draw.rectangle((x,y,r-1,b-1), outline='red')
        draw.text((1,y+5), str(i), fill='blue')
        rows.append({'line':i, 'bbox':box(node), 'text':pred.prediction, 'words':words})
    assert len(rows) == 28
    data = {'image':str(source), 'size':im.size, 'model':name, 'lines':rows}
    (out / f'c-{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    (out / f'c-{name}.txt').write_text(''.join(row['text']+'\n' for row in rows))
    preview.save(out / 'c-lines.png')
