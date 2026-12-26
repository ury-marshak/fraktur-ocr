"""Fixed M projected order; never interpret confidence ranks as reading ranks."""
from collections import Counter
from pathlib import Path
import json
import cv2
from experiments.flow.compare import assign
from experiments.order_eval.probe import pages, GOLD

OUT = Path('tmp/cuttlefisher')
cv2.setNumThreads(2)
anchors = {n: match for n,_,_,_,match in pages()}
gold = json.loads(GOLD.read_text())


def score(name, detections, conf):
    counts = Counter()
    detail = {}
    for n in '03 09 10 19 20 21'.split():
        d = json.loads(Path(f'tmp/phase-m/page{n}/reading.json').read_text())
        rows = {int(i):r for i,r in d['rows'].items()}
        order = [i for p in d['passages'] for i in p['lines']]
        assert sorted(order) == sorted(rows)
        regions = [r for r in detections[n] if r['score']>=conf and r['label'] not in ('ARTICLE-ILLUSTRATION','ARTICLE-TABLE','image','table','picture')]
        hit = assign(rows, regions)
        titles = {i for i,r in enumerate(regions) if r['label']=='ARTICLE-TITLE'}
        passage = {i:p['id'] for p in d['passages'] for i in p['lines']}
        unit = {i:r['unit'] for i,r in rows.items()}
        runs, seen = {}, set()
        for i in order:
            if hit.get(i) in titles:
                seen.add(hit[i])
            runs[i] = len(seen)
        c = Counter(lines=len(rows), covered=len(hit), titles=len(titles), used=len(seen))
        seams = []
        for p in d['passages']:
            for e in p['seams']:
                if not e['cross']:
                    continue
                l,r = e['left'],e['right']
                both = l in hit and r in hit
                same = both and hit[l]==hit[r]
                c.update(seams=1, both=int(both), same=int(same))
                seams.append([l,r,'same' if same else 'split' if both else 'missing'])
        if n in anchors:
            match = anchors[n]
            names = {i:k for k,i in match.items()}
            seq = [i for i in order if i in names]
            following = dict(zip(seq,seq[1:]))
            c['points'] = sum(i in hit for i in seq)
            for a,chain in gold[n]['articles'].items():
                for j in range(len(chain)):
                    key = f'{a}:{j}'
                    i = match.get(key)
                    k = following.get(i)
                    dst = f'{a}:{j+1}' if j+1<len(chain) else None
                    if dst:
                        c['pair'] += int(i in hit and match.get(dst) in hit)
                    for gate,group in [('box',hit),('run',runs),('M',passage),('unit',unit),('all',rows)]:
                        link = i in group and k in group and (gate=='all' or group[i]==group[k])
                        if link:
                            c[gate+'Links'] += 1
                            c[gate+'Bad'] += int(names[k].split(':')[0]!=a)
                            if names[k]==dst:
                                c[gate+'Exact'] += 1
                                c[gate+'Cross'] += int(unit[i]!=unit[k])
                        elif not dst and i is not None:
                            c[gate+'Stop'] += 1
        counts.update(c)
        detail[n] = dict(counts=c,seams=seams,regions=regions,assignment=hit)
    (OUT/f'{name}-{conf}.json').write_text(json.dumps(detail,indent=1))
    fields = 'lines covered titles used seams both same points pair'.split()
    for g in ('box','run','M','unit','all'):
        fields.extend(g+s for s in ('Exact','Links','Bad','Cross','Stop'))
    print(name,conf,*[d['counts']['covered'] for d in detail.values()], '|',*(counts[f] for f in fields))


if __name__=='__main__':
    print('model conf 03 09 10 19 20 21 | lines covered titles used seams both same points pair (Exact Links Bad Cross Stop) x box run M unit all')
    for name in ('pp','heron'):
        score(name,{Path(im['file']).parent.name[-2:]:im['regions'] for im in json.loads(Path(f'tmp/flow/{name}.json').read_text())['images']},0)
    for name in ('p1','p2','p1e','p2e'):
        boxes = {n:d['regions'] for n,d in json.loads((OUT/f'{name}.json').read_text()).items()}
        for conf in (.35,.2,.1):
            score(name,boxes,conf)
