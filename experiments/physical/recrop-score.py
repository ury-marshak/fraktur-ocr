"""Aggregate visual audit; run via python -m experiments.physical.recrop-score."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from rapidfuzz.distance.Levenshtein import distance
from fraktur_ocr.review import normalize

root = Path('tmp/physical/recrop')
with Path(__file__).with_name('recrop-audit.tsv').open() as f:
    audit = {k:(cut,ref) for k,cut,ref in list(csv.reader(f,delimiter='\t'))[1:]}
for split, ids in [('development',range(1,41)), ('validation',range(41,61))]:
    counts = defaultdict(Counter)
    for i in ids:
        src = root/f'{i}.json'
        if not src.exists():
            continue
        page = json.loads(src.read_text())
        c = counts[page['category']]
        c.update(pages=1,lines=page['total'],geometry=page['geometry'],paired=len(page['rows']))
        for row in page['rows']:
            key = f"{i}-{row['id']}"
            cut,ref = audit[key]
            c[cut] += 1
            if ref.startswith('#'):
                continue
            ref = normalize(ref)
            a,b = [distance(ref,normalize(row[k])) for k in ('before','after')]
            print(key,a,b)
            c.update(n=1,chars=len(ref),before=a,after=b,better=int(a>b),worse=int(a<b))
    print(split)
    counts['total'] = sum(counts.values(),Counter())
    cols = 'pages lines geometry paired loss clear other unclear n chars before after better worse'.split()
    print('category',*cols)
    for name,c in counts.items():
        print(name,*(c[k] for k in cols))
