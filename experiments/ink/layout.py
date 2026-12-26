"""Rerun the same views and compare line geometry to frozen Phase L."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from fraktur_ocr.pipeline import _segment_view,load_layout
from fraktur_ocr.layout.recovery import merge,windows
from .tones import OUT
from .stress import PAGES


def match(old,new):
    if not len(old) or not len(new): return []
    a=np.asarray(old)[:,None,:]
    b=np.asarray(new)[None,:,:]
    inter=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(axis=2)
    area=lambda box:(box[...,2:]-box[...,:2]).prod(axis=2)
    iou=inter/(area(a)+area(b)-inter)
    good=iou>=.5
    ii,jj=linear_sum_assignment(np.where(good,1+min(iou.shape)+iou,0),maximize=True)
    return [(int(i),int(j),round(float(iou[i,j]),3)) for i,j in zip(ii,jj) if good[i,j]]


def run(arms):
    engine=load_layout('mlx-fused')
    for arm in arms:
        for n in PAGES:
            dest=OUT/f'layout-{n}-{arm}.json'
            if dest.exists():continue
            root=Path('tmp/phase-l')/('page'+n)
            page=json.loads((root/'trace.json').read_text())
            flags=json.loads((root/'l3-eligibility.json').read_text())
            gray=cv2.imread(str(OUT/f'{n}-{arm}.png'),0)
            mode=page['segmentation']
            def view(g):
                return [(r,b,None,None) for r,b,*_ in _segment_view(g,g,engine)]
            base=view(gray)
            strips=[(x,r,view(gray[:,x:r])) for x,r in windows(gray.shape[1],mode)]
            rows=merge(base,strips,gray.shape[1],gray=gray,prefer_strips=mode=='quarters')
            old=[r['box'] for r in page['lines']]
            new=[b for r,b,*_ in rows]
            pairs=match(old,new)
            keep=[i for i in range(len(old)) if flags[str(i)]['prose']]
            found={i for i,_,_ in pairs}
            matched=len(found.intersection(keep))
            stats=dict(page=n,arm=arm,old=len(old),new=len(rows),regions=len(set(row[0] for row in rows)),
                       matched=len(pairs),eligible=len(keep),retained=matched,unmatched=len(rows)-len(pairs))
            print(stats,flush=True)
            dest.write_text(json.dumps(dict(stats=stats,old=old,new=new,pairs=pairs,keep=keep),default=int))


if __name__=='__main__':
    import sys
    run(sys.argv[1:] or ['A7','A3'])
