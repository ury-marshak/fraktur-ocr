"""Paired rectangle experiment only; consumes completed batch pages, not layout masks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw
from experiments.recovery.trim import clip_right
from fraktur_ocr.pipeline import eynollah
from fraktur_ocr.recognition.mlx_eynollah import Eynollah

ROOT = Path('tmp/physical')
OUT = ROOT/'recrop'


def pages(split):
    path = ROOT/split/'manifest.jsonl'
    done = {}
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):
            break
        job = json.loads(line)
        if job['status'] == 'done':
            done[Path(job['source']).name] = job
    with Path('tmp/corpus60/manifest.tsv').open() as f:
        for idx, meta in enumerate(csv.DictReader(f, delimiter='\t'), 1):
            if meta['split'] != split:
                continue
            job = done.get(Path(meta['file']).name)
            if job:
                yield idx, meta, job


def select(idx, meta, job):
    folio = json.loads((ROOT/'folio'/f'{idx}.json').read_text())
    assert meta['sha256'] == job['source_sha256'] == folio['sha']
    lines = json.loads((ROOT/meta['split']/job['directory']/'lines.json').read_text())['lines']
    candidates = []
    matched = 0
    for row in lines:
        x,y,r,b = row['box']
        if r-x < 10*(b-y):
            continue
        stop = clip_right(row['box'], folio['boxes'])
        if stop >= r:
            continue
        matched += 1
        if row['conflict']:
            candidates.append(dict(id=row['id'], box=row['box'], stop=stop, batch=row['raw']))
    return dict(idx=idx, file=meta['file'], category=meta['category'], total=len(lines),
                geometry=matched, rows=candidates)


def run(page, model):
    path = Path('tmp/corpus60')/page['file']
    idx = page['idx']
    with Image.open(path) as im:
        original = im.convert('L')
    pairs = []
    for row in page['rows']:
        x,y,r,b = row['box']
        h = b-y
        stop = row['stop']
        key = f"{idx}-{row['id']}"
        for name,right in [('before',r), ('after',stop)]:
            crop = original.crop((x,y,right,b))
            crop.save(OUT/f'{key}-{name}.png')
            pairs.append((0,None,crop,np.asarray(crop)))
        view = original.crop((x-h,y-h,r+h,b+h)).convert('RGB')
        d = ImageDraw.Draw(view)
        d.rectangle((h,h-1,h+r-x-1,2*h),outline='blue')
        cut = h+stop-x
        for top in [h//2,2*h]:
            d.line((cut,top,cut,top+h//2),fill='red',width=3)
        view.save(OUT/f'{key}-context.png')
    texts = iter(eynollah(pairs, lambda tiles:model.predict(tiles,batch=4,signals=True)))
    for row in page['rows']:
        row['before'], row['after'] = next(texts)[0], next(texts)[0]
    mx.clear_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=['development','validation'])
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    model = None
    for idx,meta,job in pages(args.split):
        dest = OUT/f'{idx}.json'
        if dest.exists():
            assert json.loads(dest.read_text())['script'] == digest
            continue
        page = select(idx,meta,job)
        print(idx,page['category'],page['geometry'],len(page['rows']),flush=True)
        if page['rows']:
            if model is None:
                mx.set_cache_limit(64<<20)
                model = Eynollah(mx.float32)
            run(page,model)
        page['script'] = digest
        dest.write_text(json.dumps(page,ensure_ascii=False,indent=1))


if __name__ == '__main__':
    main()
