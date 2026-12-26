"""Score order and gated successor separately; unmatched targets stay in denominator."""
from collections import Counter, defaultdict
import json
import cv2
from experiments.flow.compare import assign
from pathlib import Path
from .probe import GOLD, OUT, pages


def orders(n, rows, page, pp):
    unit = {i:r['unit'] for i,r in rows.items()}
    passage = {i:p['id'] for p in page['passages'] for i in p['lines']}
    lines = [i for p in page['passages'] for i in p['lines']]
    assert len(lines) == len(set(lines)) == len(rows)
    yield 'L3', sorted(rows), unit
    yield 'M', lines, passage
    def yx(i):
        l,t,r,b = rows[i]['box']
        return (t+b,l+r)
    yield 'YX', sorted(rows,key=yx), unit
    region = assign(rows, sorted(pp,key=lambda r:r['reading_order']))
    yield 'PP', sorted(region,key=lambda i:(region[i],yx(i))), region
    scores = json.loads((OUT/f'{n}.json').read_text())
    wins = {a:sum(p > scores[b][a] for b,p in pairs.items()) for a,pairs in scores.items()}
    first = {a:min(yx(i) for i in rows if unit[i]==a) for a in scores}
    ordered = sorted((i for i in rows if unit[i] in scores),key=lambda i:(-wins[unit[i]],first[unit[i]],unit[i],yx(i)))
    yield 'E', ordered, unit


def main():
    cv2.setNumThreads(2)
    pp = {Path(im['file']).parent.name:im['regions'] for im in json.loads(Path('tmp/flow/pp.json').read_text())['images']}
    specs = json.loads(GOLD.read_text())
    details = []
    # Post-freeze diagnostic: do numbered item openings ascend?
    starts = {'03':'1 2 3-5 7-8 10 13'.split(),
              '09':'112 113 114 115-116 117'.split(),
              '19':list(map(str,range(1,30)))}
    counts = defaultdict(Counter)
    directions = Counter()
    for n, page, rows, pts, match in pages():
        scores = json.loads((OUT/f'{n}.json').read_text())
        expected = {}
        for a,chain in specs[n]['articles'].items():
            for j in range(len(chain)):
                expected[f'{a}:{j}'] = f'{a}:{j+1}' if j+1<len(chain) else None
        names = {i:k for k,i in match.items()}
        for model,order,group in orders(n, rows, page, pp['page'+n]):
            seq = [names[i] for i in order if i in names]
            rank = {k:r for r,k in enumerate(seq)}
            c = counts[n, model]
            c.update(points=len(pts), covered=len(seq), distractors=sum(k not in expected for k in seq))
            heads = [k+':0' for k in starts.get(n,[])]
            for a,b in zip(heads,heads[1:]):
                c['numbered'] += 1
                if a in rank and b in rank:
                    c['tested'] += 1
                    c['ascending'] += int(rank[a]<rank[b])
            for src,dst in expected.items():
                here = src in rank
                nxt = (seq+[None])[rank[src]+1] if here else None
                link = nxt if nxt and group[match[src]]==group[match[nxt]] else None
                ok = here and dst in rank
                cross = src in match and dst in match and rows[match[src]]['unit']!=rows[match[dst]]['unit']
                if cross and model=='E':
                    a,b = (rows[match[k]]['unit'] for k in (src,dst))
                    directions[scores[a][b]>=.5,scores[b][a]>=.5] += 1
                if dst:
                    c.update(edges=1,both=int(ok),forward=int(ok and rank[src]<rank[dst]),adj=int(nxt==dst),hit=int(link==dst),cross=int(cross),xadj=int(cross and nxt==dst),xhit=int(cross and link==dst))
                else:
                    c.update(stops=1, stopped=int(here and link is None), stop_covered=int(here))
                c.update(links=int(bool(link)), contaminated=int(bool(link) and link.split(':')[0]!=src.split(':')[0]))
                details.append(dict(page=n,model=model,src=src,dst=dst,row=match.get(src),target=match.get(dst),covered=here,next=nxt,link=link,cross=cross))
            counts['all',model].update(c)
    (OUT/'decisions.json').write_text(json.dumps(details,indent=1))
    print('E (forward,reverse) >= .5 on cross-unit edges', directions)
    pp_points = {(r['page'], r['src']) for r in details if r['model']=='PP' and r['covered']}
    # Secondary summaries do not alter the frozen evaluation.
    for m in ('M','L3','YX','E','PP'):
        subset = [r for r in details if r['model']==m]
        comparable = [r for r in subset if all((r['page'], k) in pp_points for k in (r['src'],r['dst']))]
        clean = [r for r in subset if not (r['page']=='19' and r['src'] in ('8:2','9:0'))]
        links = [r for r in clean if r['link']]
        print(m, 'shared adjacency', sum(r['next']==r['dst'] for r in comparable),len(comparable),
              'sensitivity: correct/links/contaminated',sum(r['link']==r['dst'] for r in links),len(links),
              sum(r['link'].split(':')[0]!=r['src'].split(':')[0] for r in links))
    fields='covered points distractors both forward adj edges xadj cross hit links contaminated xhit stopped stop_covered stops ascending tested numbered'.split()
    print('page model',*fields)
    for (n,m),c in sorted(counts.items()):
        print(n,m,*(c[k] for k in fields))


if __name__ == '__main__':
    main()
