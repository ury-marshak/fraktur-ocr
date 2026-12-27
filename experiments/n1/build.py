"""Build a local review of frozen OCR lines. No new recognition or routing."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image

from experiments.ink.tones import variants

OUT = Path('tmp/n1')
CORPUS = Path('tmp/corpus60')
OCR = Path('tmp/physical/development/pages')
SAMPLE = ('1912-07_page09', 'bazar-1898-124', '1904-02_page04',
          'bazar-1888-070', 'bazar-1888-192', '1919-01_page18')


def build(row):
    path = CORPUS / row['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'Scan changed: {path}')
    record, = OCR.glob(f'{path.stem}-*/000001/lines.json')
    data = json.loads(record.read_text())
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if Path(data['source']).name != path.name or gray.shape != (data['height'], data['width']):
        raise ValueError(f'OCR mismatch: {path}')
    images = {'scan': '../../' + path.as_posix()}
    # A1 is not displayed. A2, A3 and A6 are independent of its input.
    for key, pixels in variants(gray, existing=None):
        if key in ('A2', 'A3', 'A6'):
            images[key] = f'{path.stem}-{key}.png'
            Image.fromarray(pixels).save(OUT / images[key], compress_level=2)
        if key == 'A6':
            break
    lines = [{k: line[k] for k in ('id', 'box', 'raw', 'conflict')} for line in data['lines']]
    print(path.stem, len(lines), sum(line['conflict'] for line in lines), flush=True)
    return dict(name=path.stem, category=row['category'], images=images, lines=lines,
                width=data['width'], height=data['height'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (CORPUS / 'manifest.tsv').open() as f:
        rows = {Path(r['file']).stem: r for r in csv.DictReader(f, delimiter='\t')
                if r['split'] == 'development'}
    pages = [build(rows[name]) for name in SAMPLE]
    (OUT / 'pages.js').write_text('const pages = ' + json.dumps(pages) + ';\n')
    (OUT / 'index.html').write_bytes(Path(__file__).with_name('viewer.html').read_bytes())


if __name__ == '__main__':
    main()
