"""Coordinate-based full and overlap comparisons. Never match using OCR text."""
import csv
from itertools import combinations
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from fraktur_ocr.review import normalize

ROOT = Path('tmp/segG')
WINDOWS = ('TL','TR','BL','BR')
ARMS = ('B','C','D','E','F','shift')


def geom(a, b):
    """All-pairs IoU and intersection / area of the smaller box."""
    low = np.maximum(a[:,None,:2], b[None,:,:2])
    high = np.minimum(a[:,None,2:], b[None,:,2:])
    intersect = np.maximum(0,high-low).prod(2)
    x = (a[:,2:]-a[:,:2]).prod(1)[:,None]
    y = (b[:,2:]-b[:,:2]).prod(1)[None,:]
    return intersect/(x+y-intersect), intersect/np.minimum(x,y)


def array(v):
    return np.array([b[:4] for b in v['boxes']],dtype=np.int64).reshape(-1,4)


def interior(a, rect, page):
    # Exclude lines meeting an INTERNAL crop boundary, but not the outer page edge.
    r=np.array(rect,dtype=float)
    margin=np.array(page[2:]*2)*.005
    r += (r!=page)*margin*[1,1,-1,-1]
    return (a[:,:2]>=r[:2]).all(1) & (a[:,2:]<=r[2:]).all(1)


def intersecting(a, rect):
    return (a[:,:2]<rect[2:]).all(1) & (a[:,2:]>rect[:2]).all(1)


def compare(first,second,page):
    x,y=first['rect'],second['rect']
    rect=[max(x[0],y[0]),max(x[1],y[1]),min(x[2],y[2]),min(x[3],y[3])]
    a,b=array(first),array(second)
    ia,ib=interior(a,rect,page),interior(b,rect,page)
    va,vb=intersecting(a,rect),intersecting(b,rect)
    # If a clipped line fragments just inside the seam, exclude its counterpart too.
    _,overlap=geom(a,b)
    ca=ia & ~(overlap[:,vb & ~ib]>=.5).any(1)
    cb=ib & ~(overlap[va & ~ia,:]>=.5).any(0)
    ai,bi=np.flatnonzero(ca),np.flatnonzero(cb)
    iou,_=geom(a[ai],b[bi])
    # Maximum number of IoU>=0.5 pairs, then maximum total IoU.
    i,j=linear_sum_assignment(np.where(iou>=.5,1+min(iou.shape)+iou,0),maximize=True)
    ok=iou[i,j]>=.5
    ii,jj=ai[i[ok]],bi[j[ok]]
    pairs=np.column_stack([ii,jj]).tolist()
    stats=dict(left=len(ai),right=len(bi),matched=len(pairs),
               edge_left=int((va & ~ca).sum()),edge_right=int((vb & ~cb).sum()))
    if 'texts' in first and 'texts' in second:
        for k,key in enumerate(('gp_equal','ey_equal')):
            stats[key]=sum(normalize(first['texts'][i][k])==normalize(second['texts'][j][k]) for i,j in pairs)
    return dict(rect=rect,counts=stats,pairs=pairs,
                left_only=np.setdiff1d(ai,ii).tolist(),right_only=np.setdiff1d(bi,jj).tolist(),
                edge_left=np.flatnonzero(va & ~ca).tolist(),edge_right=np.flatnonzero(vb & ~cb).tolist())


def proposals(views, frozen, diag):
    """Spatially cluster detections with little coverage by any frozen line.

    Do not treat differently split/merged lines as entirely new material.
    Require <20% combined box coverage by frozen lines. Clusters are never
    added to OCR. Each view votes at most once, regardless of overlapping hits.
    """
    page=views['A']['rect']
    base=array(frozen)
    candidates=[]
    for name,v in views.items():
        a=array(v)
        keep=interior(a,v['rect'],page)
        # Reject seam fragments overlapping a baseline line that crosses a window edge.
        if name in WINDOWS:
            _,partial=geom(a,base[~interior(base,v['rect'],page)])
            keep &= ~(partial>=.5).any(1)
        for i in np.flatnonzero(keep):
            box=a[i]
            diff=np.minimum(box[2:],base[:,2:])-np.maximum(box[:2],base[:,:2])
            fraction=np.maximum(diff,0).prod(1).sum()/np.prod(box[2:]-box[:2])
            if fraction<.2:
                candidates.append((box.tolist(),name,int(i)))
    groups=[]
    for box,name,index in sorted(candidates,key=lambda c: -(c[0][2]-c[0][0])):
        if groups:
            score=geom(np.array([box]),np.array([g['box'] for g in groups]))[0][0]
            if score.max()>=.5:
                groups[score.argmax()]['hits'].setdefault(name,index)
                continue
        groups.append(dict(box=box,hits={name:index}))
    if groups:
        evidence=diag['candidates']
        _,o=geom(np.array([g['box'] for g in groups]),np.array([c['box'] for c in evidence],int).reshape(-1,4))
        for g,overlap in zip(groups,o):
            g['support']=sorted({evidence[i]['method'] for i in np.flatnonzero(overlap>=.5)})
            g['windows']=len(set(g['hits']) & set(WINDOWS))
    return sorted(groups,key=lambda g: (-g['windows'],-len(g['hits']),g['box'][1],g['box'][0]))


def run():
    folder=ROOT/'comparisons';folder.mkdir(exist_ok=True)
    tables=[];summary=[];totals={}
    for file in sorted((ROOT/'views').glob('*.json')):
        v=json.loads(file.read_text());stem=file.stem
        if 'texts' not in v['BR']:continue
        diag=json.loads((ROOT/'diag'/file.name).read_text())
        rows=json.loads((Path('tmp/bazar')/stem/'lines.json').read_text())['lines']
        page=v['A']['rect']
        frozen=dict(rect=page,boxes=[r['box']+[r['region']] for r in rows],
                    texts=[[r['raw'][k] for k in ('german_print','eynollah')] for r in rows])
        names=[('A',k) for k in (*ARMS,*WINDOWS)]+list(combinations(WINDOWS,2))
        if page[2]>page[3]:
            v['frozen']=frozen
            names+=[('frozen',k) for k in ('A',*WINDOWS)]
        details={}
        for a,b in names:
            key=a+'-'+b
            result=compare(v[a],v[b],page)
            details[key]=result
            tables.append(dict(page=stem,pair=key,**result['counts']))
            totals.setdefault(key,Counter()).update(result['counts'])
        groups=proposals(v,frozen,diag)
        d=diag['stats']
        row=dict(page=stem,regions=d['regions'],lines=len(rows),ink=d['ink'],residual=d['residual_ink'],
                 G2=d['G2'],G3=d['G3'],G4=d['G4'],novel=len(groups),
                 two_windows=sum(g['windows']>=2 for g in groups),
                 **{k:len(view['boxes']) for k,view in v.items() if k!='frozen'})
        summary.append(row)
        (folder/file.name).write_text(json.dumps(dict(summary=row,details=details,proposals=groups)))
    if not tables:return
    for filename,data in [('pairs',tables),('pages',summary),('totals',[dict(pair=k,**d) for k,d in totals.items()])]:
        with (ROOT/f'{filename}.tsv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)),delimiter='\t')
            writer.writeheader();writer.writerows(data)
    print(len(summary),'pages',sum(row['novel'] for row in summary),'novel candidates')


if __name__=='__main__':
    run()
