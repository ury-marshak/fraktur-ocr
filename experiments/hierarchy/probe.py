"""Frozen February geometry screen; no OCR, model downloads or page edits."""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'

import cv2
import numpy as np
from sklearn.cluster import HDBSCAN
from experiments.flow.compare import assign

cv2.setNumThreads(1)
OUT = Path('tmp/hierarchy')


def orders(boxes, width, labels, texts):
    """Independent column approximation + ablation of final stable sort."""
    l, t, r, b = np.array(boxes, dtype=float).T
    x, y = (l+r)/2, (t+b)/2
    narrow = np.flatnonzero(r-l <= 1.4*np.percentile(r-l, 25)).tolist()
    seed = [i for i in narrow if labels[i] == 'text']
    if len(seed) < 2:
        seed = narrow
    clusters = defaultdict(list)
    if len(seed) >= 2:
        # sklearn counts the point itself, contrib hdbscan does not.
        model = HDBSCAN(min_cluster_size=2, min_samples=2, n_jobs=1)
        for i, k in zip(seed, model.fit_predict(x[seed, None])):
            if k >= 0:
                clusters[k].append(i)
    cols = list(clusters.values()) or [narrow.copy()]
    centers = [x[c].mean() for c in cols]
    for i in narrow:
        if not any(i in c for c in cols):
            cols[np.argmin(abs(x[i]-centers))].append(i)
    cols.sort(key=lambda c: x[c].mean())
    bounds = [(min(l[c]), max(r[c])) for c in cols]
    for i in range(len(x)):
        if i not in narrow:
            votes = [int(sum(b[c] < t[i])) if a <= r[i] and z >= l[i] else -1
                     for c, (a, z) in zip(cols, bounds)]
            cols[np.argmax(votes)].append(i)
    clustered = [i for c in sorted(cols, key=lambda c: x[c].mean()) for i in sorted(c, key=y.__getitem__)]
    bins = 15 if len(x) > 80 else 12 if len(x) > 40 else 10
    keys = [(int(l[i]/width*bins), t[i] if labels[i] == 'image' else y[i],
             texts[i].strip()[:1].islower()) for i in range(len(x))]
    return {'cluster': clustered, 'final': sorted(clustered, key=keys.__getitem__),
            'bucket': sorted(range(len(x)), key=keys.__getitem__)}, len(cols), len(keys)-len(set(keys))


def groups(labels, starts):
    # Title runs open groups, leading orphans share provisional group 0.
    result = []
    group, in_title = 0, False
    for label in labels:
        title = label in starts
        group += int(title and not in_title)
        result.append(group)
        in_title = title
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    traces, details = [], []
    for im in json.loads(Path('tmp/flow/pp.json').read_text())['images']:
        root = Path(im['file']).parent
        page = json.loads((root/'reading.json').read_text())
        rows = page['rows']
        pairs = [(s['left'], s['right']) for p in page['passages'] for s in p['seams'] if s['cross']]
        units = defaultdict(list)
        for row in rows.values():
            units[row['unit']].append(row)
        ids = list(units)
        boxes, texts = [], []
        for u in ids:
            a = np.array([row['box'] for row in units[u]])
            boxes.append([*a.min(axis=0)[:2], *a.max(axis=0)[2:]])
            texts.append(units[u][0]['text'])
        match = {int(i): ids.index(row['unit']) for i, row in rows.items()}
        regions = sorted(im['regions'], key=lambda r: r['reading_order'])
        hits = assign(rows, regions)
        labels = [r['label'] for r in regions]
        title = groups(labels, {'doc_title', 'paragraph_title'})
        doc = groups(labels, {'doc_title'})
        print(root.name, 'title runs doc / broad', max(doc), max(title))
        for level in ['unit', 'pp']:
            if level == 'pp':
                boxes = [r['bbox'] for r in regions]
                texts = ['']*len(boxes)
                for i, j in hits.items():
                    if not texts[j]:
                        texts[j] = rows[str(i)]['text']
                match = hits
                ids = list(range(1, len(boxes)+1))
            methods, count, ties = orders(boxes, page['width'], labels if level == 'pp' else ['text']*len(ids), texts)
            methods['input'] = list(range(len(ids)))
            assert all(sorted(order) == methods['input'] for order in methods.values())
            details.append(dict(page=root.name, level=level, columns=count, ties=ties,
                                orders={k:[ids[i] for i in v] for k,v in methods.items()},
                                labels=labels if level == 'pp' else None))
            for a, b in pairs:
                i, j = match.get(a), match.get(b)
                record = dict(page=root.name, level=level, lines=[a,b],
                              ids=[ids[v] if v is not None else None for v in (i,j)])
                if None not in (i, j):
                    for k, v in methods.items():
                        record[k] = v.index(j)-v.index(i)
                    if level == 'pp':
                        record.update(doc_cut=doc[i]!=doc[j], title_cut=title[i]!=title[j],
                                      sequence=labels[min(i,j):max(i,j)+1])
                traces.append(record)
    for level in ['unit', 'pp']:
        cases = [row for row in traces if row['level']==level]
        assert len(cases) == 29  # frozen pilot
        for k in methods:
            gaps = [row.get(k) for row in cases]
            counts = Counter('missing' if g is None else 'same' if not g else
                             'next' if g==1 else 'later' if g>1 else 'reverse' for g in gaps)
            print(level, k, counts)
            if level == 'pp' and k == 'input':
                assert counts == dict(missing=11, same=8, next=6, later=4)
        pages = [p for p in details if p['level']==level]
        print('ties', sum(p['ties'] for p in pages), 'changed pages after clustering vs bucket alone',
              sum(p['orders']['bucket']!=p['orders']['final'] for p in pages))
    for key in ['doc_cut', 'title_cut']:
        print(key, Counter(row[key] for row in traces if key in row and row['input']))
    for name, data in [('orders', details), ('pairs', traces)]:
        (OUT/f'{name}.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
