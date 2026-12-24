"""Full-page B3 variants and four overlapping 70% views; no production changes."""
from time import monotonic
import json
from functools import cache, partial
from PIL import Image

import cv2
import numpy as np

from infer import ROOT, SCANS, detect, components, regions, crop

ARMS = {'A':(1200,2000), 'B':(1200,2400), 'C':(1200,2800),
        'D':(1600,2400), 'E':(1600,3200), 'F':(1000,1600), 'shift':(1200,2000)}
WINDOWS = ('TL','TR','BL','BR')


@cache
def engines():
    from fraktur_ocr import pipeline as p
    from fraktur_ocr.recognition.mlx_eynollah import Eynollah
    return p, p.gp_model.load(), partial(Eynollah(p.mx.float32).predict, signals=True)


def recognize(pairs):
    if not pairs:
        return []
    p,gp,predict=engines()
    return [[a,b] for (a,_),(b,_) in zip(p.german_print(pairs,*gp),p.eynollah(pairs,predict),strict=True)]


def boxes(gray, main, lines, x=0, y=0, raw=None):
    labels = regions(main, lines)
    cc,stats,groups = components(lines,labels)
    output=[];pairs=[]
    for region,group in groups:
        result=crop(gray,cc,stats,group,original=raw)
        if result is not None:
            l,t,r,b=result[0]
            output.append([l+x,t+y,r+x,b+y,int(region)])
            if raw is not None:
                pairs.append((region,*result))
    return output,pairs


def masks(g, main_net, line_net, mw, lw, shift=False, reuse=None):
    if reuse is None:
        reuse = {}
    if ('main',mw) not in reuse:
        reuse['main',mw] = detect(g,main_net,mw,True,shift)[0]
    if ('line',lw) not in reuse:
        line=detect(g,line_net,lw,False,shift)[0]
        size=(2000,round(g.shape[0]*2000/g.shape[1]))
        reuse['line',lw]=cv2.resize(line,size,interpolation=cv2.INTER_NEAREST)
    return reuse['main',mw],reuse['line',lw]


def sweep(stem,files,main_net,line_net):
    folder=ROOT/'views';folder.mkdir(exist_ok=True)
    dest=folder/f'{stem}.json'
    result=json.loads(dest.read_text()) if dest.exists() else {}
    if result and 'texts' in result['BR']:return
    with Image.open(SCANS/f'{stem}.jpg') as im:
        raw=np.asarray(im.convert('L'))
    # The frozen landscape OCR used two independent halves. Also run a real
    # single-view baseline on the whole sheet so overlaps have a common frame.
    with np.load(files[0]) as z:
        gray=z['gray'];reuse={('main',1200):z['main'],('line',2000):z['lines']}
    if len(files)>1:
        with np.load(files[1]) as z:
            gray=np.hstack((gray,z['gray']))
        reuse={}
    h,w=gray.shape
    for name,(mw,lw) in ARMS.items():
        if name in result and name!='A':continue
        start=monotonic()
        m,l=masks(gray,main_net,line_net,mw,lw,name=='shift',None if name=='shift' else reuse)
        bb,pairs=boxes(gray,m,l,raw=raw if name=="A" and len(files)>1 else None)
        result[name]=dict(rect=[0,0,w,h],boxes=bb,seconds=round(monotonic()-start,3))
        if name=='A':
            if len(files)>1:
                result[name]['texts']=recognize(pairs)
            else:
                frozen=json.loads((ROOT.parent/'bazar'/stem/'lines.json').read_text())['lines']
                assert [v[:4] for v in bb]==[r['box'] for r in frozen]
                result[name]['texts']=[[r['raw'][k] for k in ('german_print','eynollah')] for r in frozen]
    for name in WINDOWS:
        start=monotonic()
        x,r=(0,round(.7*w)) if name[1]=='L' else (round(.3*w),w)
        y,b=(0,round(.7*h)) if name[0]=='T' else (round(.3*h),h)
        g=gray[y:b,x:r]
        m,l=masks(g,main_net,line_net,1200,2000)
        bb,pairs=boxes(g,m,l,x,y,raw[y:b,x:r])
        result[name]=dict(rect=[x,y,r,b],boxes=bb,seconds=round(monotonic()-start,3))
        result[name]['texts']=recognize(pairs)
    temp=dest.with_suffix('.part');temp.write_text(json.dumps(result));temp.replace(dest)
    print(stem,{k:len(v['boxes']) for k,v in result.items()},flush=True)
