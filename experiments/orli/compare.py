"""Descriptive order agreement with frozen M. Stdlib; no OCR strings used for matching."""
import argparse
import json
from pathlib import Path
from statistics import median


def assign(rows, lines, min_iou=.5, tolerance=.40):
    edges = []
    for j, line in enumerate(lines):
        xs, ys = zip(*line)
        a, b, y = min(xs), max(xs), median(ys)
        for i, row in rows.items():
            l,t,r,d = row['box']
            iou = (min(b,r)-max(a,l))/max(1,max(b,r)-min(a,l))
            dy = abs(y-(t+.75*(d-t)))/max(1,d-t)
            if iou >= min_iou and dy <= tolerance:
                edges.append((dy+1-iou, i, j))
    ranks, used = {}, set()
    for _,i,j in sorted(edges):
        if i not in ranks and j not in used:
            ranks[i] = j
            used.add(j)
    return ranks


def metrics(pairs, ranks):
    gaps = [ranks[b]-ranks[a] for a,b in pairs if a in ranks and b in ranks]
    return dict(total=len(pairs), covered=len(gaps), forward=sum(g>0 for g in gaps), adjacent=gaps.count(1))


def score(page, rows, pairs, name, ranks, n):
    cross = [(a,b) for a,b,c in pairs if c]
    within = [(a,b) for a,b,c in pairs if not c]
    print(page, name, 'matched/rows/pred', len(ranks),len(rows),n,
          'within',metrics(within,ranks),'cross',metrics(cross,ranks),
          'cross ranks (zero-based)',[(a,b,ranks.get(a),ranks.get(b)) for a,b in cross])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu','mps','controls'], default='controls')
    parser.add_argument('pages', nargs='*', default=['09','10','20'])
    args = parser.parse_args()
    for page in args.pages:
        data = json.loads(Path(f'tmp/phase-m/page{page}/reading.json').read_text())
        rows = {int(i):r for i,r in data['rows'].items()}
        pairs = [(s['left'],s['right'],s['cross']) for p in data['passages'] for s in p['seams']]
        if args.device == 'controls':
            for name, seq in [('ID', sorted(rows)), ('top-left',sorted(rows,key=lambda i:rows[i]['box'][1::-1]))]:
                ranks = {i:j for j,i in enumerate(seq)}
                synthetic = []
                for i in seq:
                    l,t,r,d = rows[i]['box']
                    y = t+.75*(d-t)
                    synthetic.append([(l,y),(r,y)])
                assert assign(rows, synthetic) == ranks
                score(page,rows,pairs,name,ranks,len(rows))
            assert metrics([(0,1),(1,2),(2,0),(2,3)],{0:0,1:2,2:3}) == dict(total=4,covered=3,forward=2,adjacent=1)
        else:
            result = json.loads(Path(f'tmp/orli/{args.device}-{page}.json').read_text())
            assert result['size'] == [data['width'],data['height']]
            print(page, {k:v for k,v in result.items() if k != 'lines'})
            for iou,tol in [(.5,.4),(.7,.25)]:
                ranks = assign(rows,result['lines'],iou,tol)
                score(page,rows,pairs,f'Orli {iou}/{tol}',ranks,result['n'])


if __name__ == '__main__':
    main()
