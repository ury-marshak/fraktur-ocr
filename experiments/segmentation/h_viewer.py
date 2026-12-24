"""Build the offline Phase H viewer; no inference or original scans required.

From the repo root:
    source kraken-env.sh && PYTHONPATH=. python3 experiments/segmentation/h_viewer.py
Open tmp/H/index.html directly. Rerun and reload to pick up new windows.
"""
import json
import math
from pathlib import Path
import sys
from time import time_ns

ROOT = Path('tmp/H')
MODELS = ('eynollah', 'heron', 'ds', 'dl', 'v8', 'historic')
SPLIT = {'bazar-1888-066', 'bazar-1888-221'}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def pack(data):
    return json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')


def coords(values, length):
    return isinstance(values, list) and len(values) == length and all(math.isfinite(x) for x in values)


def valid(window):
    try:
        return (coords(window['rect'], 4) and isinstance(window['detections'], list)
                and all(isinstance(d['kind'], str) and coords(d['box'], 4)
                        and (d.get('score') is None or math.isfinite(d['score']))
                        and all(coords(p, 2) for p in d.get('polygon') or [])
                        for d in window['detections']))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def export(stem, model, arms, rects):
    path = ROOT / model / f'{stem}.json'
    try:
        results = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f'Skipping {path}: {exc}', file=sys.stderr)
        return {}
    if not isinstance(results, dict):
        print(f'Skipping {path}: expected a window map', file=sys.stderr)
        return {}

    # A window belongs to the first arm that uses it. Aliases and mixed grids
    # can then load the same chunks without duplicating any predictions.
    owners = {}
    for arm, ids in arms.items():
        chunk = {}
        for key in ids:
            if key not in results:
                continue
            window = results.pop(key)
            if not valid(window):
                print(f'Skipping {path} window {key}', file=sys.stderr)
                continue
            owners[key] = arm
            rects[key] = window['rect']
            chunk[key] = window['detections']
        if chunk:
            # Classic scripts work under file://. No fetch, module imports or
            # long-lived global holding the full set of detections.
            dest = ROOT / 'viewer' / model / stem / f'{arm}.js'
            write(dest, f'document.currentScript.data={pack(chunk)};\n')
    return owners


def main():
    plan = json.loads((ROOT / 'plan.json').read_text())
    pages = {}
    for stem, info in plan.items():
        arms, rects = info['arms'], {}
        have = {m: export(stem, m, arms, rects) for m in MODELS}
        pages[stem] = dict(size=info['size'], arms=arms, rects=rects, have=have,
                           baseline='H3b' if stem in SPLIT else 'H1a')
    data = dict(pages=pages, models=MODELS, version=str(time_ns()))
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    script = Path(__file__).with_suffix('.js').read_text(encoding='utf-8')
    write(ROOT / 'index.html', template.replace('__SCRIPT__', script).replace('__DATA__', pack(data)))
    counts = [f"{m}: {sum(len(p['have'][m]) for p in pages.values())}" for m in MODELS]
    print(f"{ROOT / 'index.html'} · {len(pages)} pages · windows: {', '.join(counts)}")


if __name__ == '__main__':
    main()
