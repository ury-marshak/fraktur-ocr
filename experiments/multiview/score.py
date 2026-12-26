"""Compare views in line-ID space; tile ranks are never page ranks."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from screen import OUT, PAGES, page, cv2
from experiments.flow.compare import polygon


def view(rows, regions, window):
    x,y,u,v = window
    polys = [polygon(r) for r in regions]
    text, art = {}, set()
    for i,row in rows.items():
        a,b,c,d = row['box']
        px,py = (a+c)/2,(b+d)/2
        if not (x <= px < u and y <= py < v):
            continue
        for j,poly in enumerate(polys):
            if cv2.pointPolygonTest(poly,(px-x,py-y),False) < 0:
                continue
            if regions[j]['label'] in ('image','picture','table'):
                art.add(i)
            elif i not in text or regions[j]['score'] > regions[text[i]]['score']:
                text[i] = j
    return text, art


def relation(mapping, l, r, name):
    if not {l,r} <= mapping.keys():
        return None
    gap = mapping[r]-mapping[l]
    if gap == 0:
        return 'same'
    if name == 'heron':
        return 'separate'
    return 'next' if gap == 1 else 'later' if gap > 0 else 'reverse'


def score(n, name, prefix):
    data = json.loads((page(n)/'reading.json').read_text())
    rows = {int(i):row for i,row in data['rows'].items()}
    pairs = [(e['left'],e['right']) for p in data['passages'] for e in p['seams'] if e['cross']]
    full = json.loads(Path(f'tmp/flow/{name}.json').read_text())['images']
    regions = next(f['regions'] for f in full if Path(f['file']).parent == page(n))
    tiles = json.loads((OUT/f'{prefix}{name}{n}.json').read_text())
    views = [dict(regions=regions, window=[0,0,data['width'],data['height']])] + tiles
    for rec in views:
        if name == 'pp':
            rec['regions'].sort(key=lambda r:r['reading_order'])
    (f, fa), *local = [view(rows, **rec) for rec in views]
    t = set().union(*(m for m,a in local))
    ta = set().union(*(a for m,a in local))
    add = t-f.keys()
    detail = dict(full=set(f), tile=t, union=t|f.keys(), added=add, lost=f.keys()-t,
                  added_full_art=add & fa, added_tile_art=add & ta,
                  added_same_view_art=add & set().union(*(m.keys() & a for m,a in local)),
                  added_clear=add-fa-ta, full_conflict=f.keys() & fa, tile_conflict=t & ta,
                  union_conflict=(t|f.keys()) & (ta|fa),
                  repeated={i for i in add if sum(i in m for m,a in local)>1})
    counts = dict(lines=len(rows), **{k:len(v) for k,v in detail.items()})
    links = []
    for l,r in pairs:
        loc = [relation(m,l,r,name) for m,a in local]
        links.append(dict(pair=[l,r], full=relation(f,l,r,name),
                          tiles={j:s for j,s in enumerate(loc) if s}, union={l,r} <= detail['union']))
    # Compare direction only for pairs resolved to distinct regions in both views.
    comparisons = Counter()
    if name == 'pp':
        for l,r in combinations(sorted(rows),2):
            signs = [(m[l] < m[r]) if l in m and r in m and m[l]!=m[r] else None
                     for m,a in [(f,fa),*local]]
            votes = set(signs[1:])-{None}
            if votes and signs[0] is not None:
                comparisons['comparable'] += 1
                comparisons['any_flip'] += (not signs[0]) in votes
            if sum(s is not None for s in signs[1:]) > 1:
                comparisons['multi'] += 1
                comparisons['disagree'] += len(votes)>1
    print(name,n,counts,dict(comparisons))
    for link in links:
        print(link)
    return dict(counts=counts, links=links, comparisons=comparisons, ids={k:sorted(v) for k,v in detail.items()})


if __name__ == '__main__':
    prefix = sys.argv[1] if len(sys.argv)>1 else ''
    result = {name:{n:score(n,name,prefix) for n in PAGES} for name in ('pp','heron')}
    (OUT/f'{prefix}score.json').write_text(json.dumps(result, indent=1))
