"""N3: bounded OSD feasibility screen. No OCR changes or automatic rotations."""
import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

from .pilot import OUT, TURNS

CORPUS = Path('tmp/corpus60')
MIN_CONFIDENCE = 5.0  # OSD units, not a probability


def detect(image, turn):
    start = perf_counter()
    buf = BytesIO()
    view = image.transpose(TURNS[turn]) if turn else image
    view.save(buf, format='PNG', compress_level=1)
    result = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '0', '-l', 'osd', '--dpi', '200'],
                            input=buf.getvalue(), capture_output=True, timeout=15,
                            env=dict(os.environ, OMP_THREAD_LIMIT='1'))
    fields = dict(l.split(': ', 1) for l in result.stdout.decode().splitlines() if ': ' in l)
    if 'Rotate' not in fields:
        if 'Too few characters' not in result.stderr.decode():
            raise RuntimeError(result.stderr.decode())
        return None, None, perf_counter()-start
    return int(fields['Rotate']), float(fields['Orientation confidence']), perf_counter()-start


def screen(item):
    idx, row = item
    path = CORPUS / row['file']
    folder = Path('tmp/physical') / row['split'] / 'pages'
    record, = folder.glob(f'{path.stem}-*/000001/lines.json')
    lines = json.loads(record.read_text())['lines']
    long = sum(not l['conflict'] and sum(c.isalpha() for c in l['raw']['eynollah']) >= 10 for l in lines)
    gate = len(lines) >= 10 and not long
    # Probe all originals for false alarms. Only ordinary validation pages get synthetic turns.
    turns = range(4) if row['split'] == 'validation' and row['category'] != 'pattern' else [0]
    with Image.open(path) as src:
        src.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        im = src.convert('L')
    rows = []
    for turn in turns:
        correction, confidence, seconds = detect(im, turn)
        # Tesseract Rotate is clockwise. Keep source unless a quarter turn is supported.
        proposed = correction if correction in (90, 270) and confidence >= MIN_CONFIDENCE else 0
        rows.append(dict(row=idx, name=path.stem, category=row['category'], lines=len(lines),
                         long_agreements=long, original_gate=gate, applied_ccw=turn*90,
                         osd_cw=correction, confidence=confidence, proposed_cw=proposed,
                         seconds=round(seconds, 3)))
    return rows


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with (CORPUS/'manifest.tsv').open() as f:
        items = list(enumerate(csv.DictReader(f, delimiter='\t'), 1))
    with ThreadPoolExecutor(max_workers=4) as pool, (OUT/'screen.tsv').open('w') as f:
        writer = None
        results = []
        for rows in pool.map(screen, items):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0], delimiter='\t')
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            results.extend(rows)
    originals = [r for r in results if r['applied_ccw'] == 0]
    print('Original gate:', [r['row'] for r in originals if r['original_gate']])
    print('Original proposals:', [(r['row'], r['proposed_cw']) for r in originals if r['proposed_cw']])
    for angle in (90, 180, 270):
        trials = [r for r in results if r['applied_ccw'] == angle]
        proposals = [r for r in trials if r['proposed_cw']]
        print(angle, 'trials:', len(trials), 'raw correct:', sum(r['osd_cw'] == angle for r in trials),
              'proposals:', len(proposals), 'correct:', sum(r['proposed_cw'] == angle for r in proposals))
    print('Median seconds per probe:', median(r['seconds'] for r in results))


if __name__ == '__main__':
    main()
