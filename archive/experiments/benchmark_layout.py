"""Experiment B: reconstruct and recognize complete pages, without sample boxes."""
from pathlib import Path
import sys,json,time
from collections import defaultdict
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
from benchmark_lines import mx,net,RecognitionTaskModel,config,BBoxLine,recognize

root=Path('tmp/expB')


def components(mask,regions):
    # Assign intact neural components by majority area. Ignore a component
    # if less than half of its area is covered by predicted text regions.
    _,cc,stats,_=cv2.connectedComponentsWithStats(mask)
    grouped=defaultdict(list)
    for i,(x,y,w,h,a) in enumerate(stats):
        if not i or w<16 or h<5 or a<100:continue
        sl=np.s_[y:y+h,x:x+w];votes=np.bincount(regions[sl][cc[sl]==i]);votes[0]=0
        if votes.sum()<a*.5:continue
        grouped[int(votes.argmax())].append(i)
    lines=[]
    for rid,ids in sorted(grouped.items()):
        parent={i:i for i in ids}
        def find(i):
            while parent[i]!=i:i=parent[i]
            return i
        for n,i in enumerate(ids):
            x,y,w,h,_=stats[i]
            for j in ids[:n]:
                l,t,u,v,_=stats[j]
                if min(y+h,t+v)-max(y,t)<.60*max(h,v):continue
                if min(x+w,l+u)-max(x,l)>.10*min(w,u):continue
                parent[find(i)]=find(j)
        merged=defaultdict(list)
        for i in ids:merged[find(i)].append(i)
        for group in sorted(merged.values(),key=lambda g:min(stats[i,1] for i in g)):
            lines.append((rid,tuple(group)))
    return cc,stats,lines


def crop(gray,cc,stats,group,*,original=None):
    sx=gray.shape[1]/cc.shape[1];sy=gray.shape[0]/cc.shape[0]
    a=stats[list(group)];x,y=np.maximum(0,a[:,:2].min(0)-5);r,b=(a[:,:2]+a[:,2:4]).max(0)+5
    r=min(r,cc.shape[1]);b=min(b,cc.shape[0]);sl=cc[y:b,x:r]
    l,t,u,v=round(x*sx),round(y*sy),round(r*sx),round(b*sy)
    own=np.isin(sl,group)
    mask=cv2.dilate(own.astype('B'),np.ones((7,7),'B'));mask[(sl!=0)&~own]=0
    outside=cv2.resize(mask,(u-l,v-t),interpolation=cv2.INTER_NEAREST)==0
    # Straighten the detected line from its mask, without any manual zones.
    yy,xx=np.nonzero(own);slope=0.
    if r-x>90:
        dx=xx-xx.mean();slope=float(np.clip(dx@(yy-yy.mean())/(dx@dx),-.045,.045))
    def extract(page):
        pix=page[t:v,l:u].copy()
        pix[outside]=255
        if not slope:return pix
        matrix=np.float32([[1,0,0],[-slope,1,slope*(u-l)/2]])
        return cv2.warpAffine(pix,matrix,(u-l,v-t),flags=cv2.INTER_CUBIC,borderValue=255)
    pix=extract(gray)
    yy,xx=np.nonzero(pix<156)
    if len(xx)<10:return None
    left,top=max(0,int(xx.min())-2),max(0,int(yy.min())-2)
    right,bot=min(u-l,int(xx.max())+3),min(v-t,int(yy.max())+3)
    if bot-top<6 or (right-left)/(bot-top)>110:return None
    box=(l+left,t+top,l+right,t+bot)
    result=box,Image.fromarray(pix[top:bot,left:right])
    if original is None:return result
    # Use the enhanced ink bounds for both models, even on low-contrast originals.
    return (*result,extract(original)[top:bot,left:right])


def run(f,arms,ocr):
    year=f.name[:4];folder=root/year;gray=cv2.imread(str(f),0)
    mask=cv2.imread(str(folder/'lines.png'),0);crops={};jobs={}
    for arm in arms:
        if arm=='B6':
            (root/arm).mkdir(exist_ok=True)
            cv2.imwrite(str(root/arm/f'{year}.png'),np.ones(mask.shape,np.uint16))
        regions=cv2.imread(str(root/arm/f'{year}.png'),-1)
        assert regions.shape==mask.shape and regions.ndim==2
        cc,stats,lines=components(mask,regions);jobs[arm]=lines
        for _,group in lines:
            if group not in crops:crops[group]=crop(gray,cc,stats,group)
    valid=[g for g,c in crops.items() if c is not None]
    items=[(BBoxLine(id=str(i),bbox=crops[g][0]),crops[g][1]) for i,g in enumerate(valid)]
    texts={}
    for start in range(0,len(items),200):
        texts.update(zip(valid[start:start+200],recognize(items[start:start+200],*ocr),strict=True))
    for arm,lines in jobs.items():
        rows=[dict(region=r,box=crops[g][0],text=texts[g],parts=len(g)) for r,g in lines if g in texts]
        (folder/f'{arm}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
        print(year,arm,len(rows),len(set(r['region'] for r in rows)),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(3);mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    ocr=(model,config(model,'cpu',96),net.GermanPrint.load('models/german_print_fp16.safetensors'))
    for f in sorted(Path('tmp/heldout').glob('*-levels.png')):run(f,sys.argv[1:] or ['B1','B2','B3','B4','B5','B6'],ocr)
