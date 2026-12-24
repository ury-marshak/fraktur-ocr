"""Generate the development-only inference schedule without running any models."""
import csv
import json
from pathlib import Path
from h0 import ROOT, CORPUS, MODELS, sha

GEOMETRIES = [(1,1.),(2,.8),(2,.7),(2,.6),(2,.55),(2,.5),(3,.5),(3,.45),(3,.4),(3,1/3)]


def axis(length,n,portion):
    if n==1:return [(0,length)]
    stride=(1-portion)/(n-1)
    intervals=[(round(i*stride*length),round((i*stride+portion)*length)) for i in range(n)]
    assert intervals[0][0]==0 and intervals[-1][1]==length
    assert all(0<=x<r<=length for x,r in intervals)
    assert all(a[1]>=b[0] for a,b in zip(intervals,intervals[1:]))
    return intervals


def plan(w,h):
    windows={}
    for idx,(n,portion) in enumerate(GEOMETRIES):
        name='H1'+chr(97+idx)
        for i,(t,b) in enumerate(axis(h,n,portion)):
            for j,(l,r) in enumerate(axis(w,n,portion)):
                windows.setdefault((l,t,r,b),[]).append([name,i,j])
    assert sum(map(len,windows.values()))==57
    return [dict(rect=rect,uses=uses) for rect,uses in windows.items()]


def main():
    for entry in (CORPUS/'split.sha256').read_text().splitlines():
        digest,name=entry.split()
        assert sha(CORPUS/name)==digest
    with (CORPUS/'development.tsv').open() as f:
        dev=list(csv.DictReader(f,delimiter='\t'))
    assert len(dev)==40
    pages={}
    for row in dev:
        src=CORPUS/row['file']
        assert row['split']=='development' and src.parent==CORPUS/'development' and sha(src)==row['sha256']
        w,h=int(row['width']),int(row['height'])
        pages[src.stem]=dict(file=row['file'],sha256=row['sha256'],size=[w,h],windows=plan(w,h))
    assert len(pages)==40
    (ROOT/'schedule.json').write_text(json.dumps(dict(models=MODELS,geometries=GEOMETRIES,pages=pages)))
    print(len(pages),'pages,',sum(len(p['windows']) for p in pages.values())*len(MODELS),'distinct model windows')

if __name__=='__main__':main()
