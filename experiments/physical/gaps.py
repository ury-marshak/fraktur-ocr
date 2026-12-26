"""Offline audit of existing receipts. Run from repo root as a module."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw
from experiments.folio.trace_gaps import overlap

root = Path('tmp/physical')
corpus = Path('tmp/corpus60')
rows = dict(enumerate(csv.DictReader((corpus/'manifest.tsv').open(), delimiter='\t'), 1))
anchors = json.loads(Path('experiments/mixed/boxes.json').read_text())


def turn(i, box):
    x,y,r,b = box
    w,h = int(rows[i]['width']), int(rows[i]['height'])
    if i == 9:
        return [h-b,x,h-y,r]
    if i == 39:
        return [y,w-r,b,w-x]
    return box


def coverage(a, boxes):
    x,y,r,b = a
    hits = [(max(x,l), min(r,u), j) for j,(l,t,u,v) in enumerate(boxes)
            if overlap(a,[l,t,u,v]) and .4 <= (v-t)/(b-y) <= 1.8]
    total, end = 0,x
    for l,u,j in sorted(hits):
        total += max(0, u-max(l,end))
        end = max(u,end)
    return dict(union=total/(r-x), best=max([(u-l)/(r-x) for l,u,j in hits], default=0),
                hits=[j for l,u,j in hits])


def sheet(sample, raw, dest):
    canvas = Image.new('RGB',(850,115*len(sample)), 'white')
    pen = ImageDraw.Draw(canvas)
    for i in sorted({s['page'] for s in sample}):
        page = Image.open(corpus/rows[i]['file']).convert('RGB')
        for n,s in enumerate(sample):
            if i != s['page']:
                continue
            x,y,r,b = s['box']
            h = b-y
            rect = [max(0,x-3*h), max(0,y-h), min(page.width,r+3*h), min(page.height,b+h)]
            crop = page.crop(rect)
            p = ImageDraw.Draw(crop)
            for box,color in [(a,'blue') for a in raw[i]] + [(s['box'],'red')]:
                l,t,u,v = box
                p.rectangle((l-rect[0],t-rect[1],u-rect[0],v-rect[1]),outline=color,width=max(1,h//35))
            crop.thumbnail((740,110))
            canvas.paste(crop,(105,n*115))
            pen.text((4,115*n+30),f"{s['key']}\n{s['category']}\n{s['band']}", fill='black')
    canvas.save(dest)


def run(split):
    out = root/'gaps'/split
    out.mkdir(parents=True, exist_ok=True)
    d = root/split
    done = {Path(r['source']).name:r for r in map(json.loads,(d/'manifest.jsonl').read_text().splitlines())
            if r['status']=='done'}
    pages, extra, fixed, raw = [], [], {}, {}
    groups = defaultdict(list)
    for i,row in rows.items():
        if row['split'] != split or Path(row['file']).name not in done:
            continue
        rec = done[Path(row['file']).name]
        f = json.loads((root/'folio'/f'{i}.json').read_text())
        assert f['sha'] == row['sha256'] == rec['source_sha256']
        raw[i] = [l['box'] for l in json.loads((d/rec['directory']/'lines.json').read_text())['lines']]
        counts = Counter()
        for j,box in enumerate(f['boxes']):
            if any(overlap(box,a) for a in raw[i]):
                continue
            x,y,r,b = box
            band = 'wide' if r-x >= 5*(b-y) else ('mid' if r-x >= 2*(b-y) else 'short')
            counts[band] += 1
            s = dict(page=i,key=f'{i}:{j}',box=box,category=row['category'],band=band)
            extra.append(s)
            groups[row['category'],band].append(s)
        pages.append(dict(page=i, category=row['category'], raw=len(raw[i]), folio=len(f['boxes']),
                          wide=counts['wide'], mid=counts['mid'], short=counts['short']))
        for k,a in anchors.items():
            if k.startswith(f'{i}.'):
                fixed[k] = {label:coverage(a,[turn(i,b) for b in boxes]) for label,boxes in
                            [('raw',raw[i]),('folio',f['boxes']),('both',raw[i]+f['boxes'])]}
    sample = []
    for (cat,band),group in sorted(groups.items()):
        ranked = sorted(group,key=lambda s:hashlib.sha256(s['key'].encode()).digest())
        sample.extend(ranked[:{'wide':4, 'mid':3, 'short':1}[band]])
    # Separately inspect the longest line-like gap on each page not already in sample.
    top = []
    for i in raw:
        options = [s for s in extra if s['page']==i and s['band']!='short']
        if options:
            longest = max(options,key=lambda s:s['box'][2]-s['box'][0])
            if longest not in sample:
                top.append(longest)
    other = [s for s in extra if s not in sample+top]
    wide = sorted([s for s in other if s['band']=='wide'],
                  key=lambda s:hashlib.sha256(s['key'].encode()).digest())[:30]
    # Look for residuals right beside existing lines, longest one per page.
    near = []
    for i in raw:
        options = []
        for s in other:
            if s['page'] != i or s['band']=='wide':
                continue
            x,y,r,b = s['box']
            if any(.6 <= (v-t)/(b-y) <= 1.6 and u-l >= 4*(v-t)
                   and abs(t+v-y-b) <= .6*(b-y) and max(x-u,l-r) <= b-y
                   for l,t,u,v in raw[i]):
                options.append(s)
        if options:
            near.append(max(options,key=lambda s:s['box'][2]-s['box'][0]))
    audits = [('sample',sample),('top',top),('wide',wide),('near',near)]
    for name,data in [('pages',pages),('extra',extra),('fixed',fixed),*audits]:
        (out/(name+'.json')).write_text(json.dumps(data,indent=1))
    for p in pages:
        print(*p.values())
    for label in ['raw','folio','both']:
        print(label,len(fixed), Counter((v[label]['best']>=.8,v[label]['union']>=.8) for v in fixed.values()),
              [k for k,v in fixed.items() if v[label]['union']<.8])
    if 'sheet' in sys.argv:
        for group,items in audits:
            for n in range(0,len(items),12):
                sheet(items[n:n+12],raw,out/f'{group}{n}.png')


if __name__ == '__main__':
    run(sys.argv[1])
