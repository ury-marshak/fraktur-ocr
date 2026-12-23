"""Eynollah general: keep splits/scale identical across the six input pairs."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from margin_run import rows,source
import expc_cnn as cnn

base=Path('tmp/binphase')

def inputs(row):
    key=row['id'];enh=cv2.imread(row['path']);raw=cv2.imread(str(base/'raw'/f'{key}.png'))
    binary=base/'neural'/f'{key}.png'
    neural=cv2.imread(str(binary)) if binary.exists() else None
    otsu=cv2.cvtColor(cv2.threshold(enh[:,:,0],0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1],cv2.COLOR_GRAY2BGR)
    return [(enh,otsu),(enh,enh),(enh,neural),(raw,neural),(raw,raw),(neural,neural)]

def prepare(record,h,w):
    row,arm,pad=record;variants=inputs(row);a,b=variants[arm];enh=variants[0][0]
    assert a.shape==b.shape==enh.shape
    cut=cnn.split_point(enh,h);n=int(enh.shape[0]*pad/2)
    def transform(x):return cnn.normalize(cv2.copyMakeBorder(x,n,n,n,n,cv2.BORDER_CONSTANT,value=(255,255,255)),h,w)
    return [(transform(a[:,s]),transform(b[:,s])) for s in ([slice(None,cut),slice(cut,None)] if cut else [slice(None)])]

if __name__=='__main__':
    arms=list(map(int,sys.argv[1:]))
    dest=base/('run'+''.join(map(str,arms)));dest.mkdir(exist_ok=True)
    data=[dict(id=f'B{arm}-{p}-{r["id"]}',path=[r,arm,p/100]) for arm in arms for p in (0,10) for r in rows]
    (dest/'manifest.json').write_text(json.dumps(data))
    cnn.ROOT=dest;cnn.WORK=dest;cnn.prepare=prepare;cnn.run('C3')
    result=json.loads((dest/'C3.json').read_text());assert len(result)==len(data)
    for a in arms:
        for p in (0,10):
            out={r['id']:result[f'B{a}-{p}-{r["id"]}'] for r in rows}
            (base/f'B{a}-{p}.json').write_text(json.dumps(out,ensure_ascii=False))
