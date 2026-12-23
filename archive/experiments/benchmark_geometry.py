"""Re-segment transformed zones, match line centers geometrically, score both models."""
import csv, json, sys
from dataclasses import replace
from time import perf_counter
import cv2
import numpy as np
import mlx.core as mx
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from geometry_fit import group, out
from kraken_pages import PAGES, layout, deskew, root, RecognitionTaskModel, Segmentation
from benchmark_mlx import config
from compare_kraken import normalize, distance
import mlx_german_print as net
from benchmark_dewarp import run


def warp(raw,p,method,params,zones):
    w,h=raw.size
    if method in ('uvdoc','cubic'):
        with np.load(out/f'{method}-{p}.npz') as g:
            gx,gy=g['x'],g['y']
        def field(x,y):
            coords=[y*((gx.shape[0]-1)/(h-1)), x*((gx.shape[1]-1)/(w-1))]
            return [map_coordinates(a,coords,order=1,mode='nearest') for a in (gx,gy)]
        def forward(name,x,y):
            u,v=x.copy(),y.copy()
            for _ in range(12):
                a,b=field(u,v);u+=x-a;v+=y-b
            return u,v
        # Endpoint-aligned bilinear grid, matching UVDoc's align_corners=True.
        xx,yy=np.meshgrid(np.linspace(0,gx.shape[1]-1,w,dtype='f'),np.linspace(0,gx.shape[0]-1,h,dtype='f'))
        maps=[cv2.remap(a.astype('f'),xx,yy,cv2.INTER_LINEAR) for a in (gx,gy)]
        image=Image.fromarray(cv2.remap(np.asarray(raw),*maps,cv2.INTER_CUBIC,borderValue=255))
        return image,forward
    def shift(name,x):
        if method=='none': return 0.
        if method=='manual': return .021*(x-w*.51) if name=='article' else 0.
        if name not in params: return 0.
        a=params[name]; d=x-(w*.51 if name=='article' else a['mid'])
        return a['slope']*d+(a['quad']*(x-a['mid'])**2 if method=='smooth' else 0.)
    def forward(name,x,y): return x,y-shift(name,x)
    if method in ('none','manual'):
        return deskew(raw.copy(),.021 if p==2 and method=='manual' else 0.),forward
    im=raw.copy();scale=w/1000
    for name,t,*bands in zones:
        key=group(p,name)
        for l,r,b in bands:
            x,y,x1,y1=[round(a*scale) for a in (l,t,r,b)];t=b
            xx,yy=np.meshgrid(np.arange(x,x1,dtype='f'),np.arange(y,y1,dtype='f'))
            dy=shift(key,xx)
            if np.any(dy):
                patch=cv2.remap(np.asarray(raw),xx,(yy+dy).astype('f'),cv2.INTER_CUBIC,borderValue=255)
                im.paste(Image.fromarray(patch),(x,y))
    return im,forward


def segment(im,p,zones,method,forward):
    if method not in ('uvdoc','cubic'): return list(layout(im,zones))
    # Transfer the actual zone masks, not the old OCR boxes. Reuse the original
    # projection detector with one width band for each transformed scan row.
    scale=im.width/1000; moved=[]
    for name,t,*bands in zones:
        mask=np.zeros((im.height,im.width),np.uint8)
        for l,r,b in bands:
            x=np.linspace(l,r,50); y=np.linspace(t,b,50)
            xx=np.r_[x,x*0+r,x[::-1],x*0+l]*scale
            yy=np.r_[y*0+t,y,y*0+b,y[::-1]]*scale
            u,v=forward(name,xx,yy)
            cv2.fillPoly(mask,[np.rint(np.c_[u,v]).astype('i')],1);t=b
        rows=np.flatnonzero(mask.any(1))
        if not len(rows): continue
        band=[]
        for j in range(rows[0],rows[-1]+1):
            x=np.flatnonzero(mask[j]); l,r=(x[0],x[-1]+1) if len(x) else (0,1)
            band.append((l/scale,r/scale,(j+1)/scale))
        moved.append((name,rows[0]/scale,*band))
    return list(layout(im,moved))


def match(p,base,lines,forward,w):
    # One-to-one assignment inside each zone. Never consult OCR or references.
    costs=np.full((len(base),len(lines)),1e5)
    for i,line in enumerate(base):
        name=line.id.rsplit('_',1)[0];key=group(p,name)
        l,t,r,b=line.bbox; x=np.linspace(l,r,9);y=np.full_like(x,(t+b)/2)
        if key=='article': y+=.021*(x-w*.51)
        u,v=forward(key,x,y)
        for j,other in enumerate(lines):
            if other.id.rsplit('_',1)[0]!=name:continue
            a,c,d,e=other.bbox
            dy=abs(np.median(v)-(c+e)/2)/max(b-t,e-c)
            overlap=(min(d,u.max())-max(a,u.min()))/max(1,d-a,u.max()-u.min())
            if dy<.65 and overlap>.25: costs[i,j]=dy+.25*(1-overlap)
    return {int(i):int(j) for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<1}


def evaluate(p,stem,zones,method,models,refs):
    raw=Image.open(root/f'{stem}-levels.png').convert('L')
    base=list(layout(deskew(raw.copy(),.021 if p==2 else 0),zones))
    fit=json.loads((out/f'fit-{p}.json').read_text());start=perf_counter()
    im,forward=warp(raw,p,method,fit['params'],zones)
    lines=segment(im,p,zones,method,forward);elapsed=perf_counter()-start
    mapping=match(p,base,lines,forward,im.width)
    residual=[]
    for trace in fit['traces']:
        u,v=forward(trace['zone'],np.array(trace['x']),np.array(trace['y']))
        residual.append(np.ptp(v))
    dest=out/f'{method}-{p}';dest.mkdir(exist_ok=True)
    im.copy().resize((750,round(750*im.height/im.width))).save(dest/'preview.png')
    for i in refs:
        if i in mapping: im.crop(lines[mapping[i]].bbox).save(dest/f'{i}.png')
    def ratio(j):
        x,y,r,b=lines[j].bbox;return (r-x)/(b-y)
    order=sorted(range(len(lines)),key=ratio)
    seg=Segmentation(type='bbox',imagename=stem,text_direction='horizontal-lr',script_detection=False,lines=[lines[i] for i in order])
    report=dict(page=p,method=method,detected=len(lines),matched=len(mapping),missing_refs=sorted(set(refs)-mapping.keys()),
                median_drift=float(np.median(residual)),p90_drift=float(np.percentile(residual,90)),warp_segment_s=elapsed)
    for name,(model,cfg,engine) in models.items():
        for mode in (['resize','kraken','mlx'] if method in ('auto','smooth') else ['resize']):
            text,_,timing=run(mode,(im,seg,order),model,cfg,engine,allow_blank=True)
            by_id=[text[mapping[i]] if i in mapping else '' for i in range(len(base))]
            errors=sum(distance(ref,normalize(by_id[i])) for i,ref in refs.items())
            report[name+'-'+mode]=dict(edits=errors,ocr_s=timing['total'],blank=sum(not t.strip() for t in text))
            (dest/f'{name}-{mode}.json').write_text(json.dumps(by_id,ensure_ascii=False,indent=2))
    (dest/'results.json').write_text(json.dumps(report,indent=2));print(report,flush=True)


if __name__=='__main__':
    mx.set_default_device(mx.gpu);mx.enable_compile();net._step=mx.compile(net._step)
    models={}
    for name in ('german_print','digitue'):
        m=RecognitionTaskModel.load_model(f'models/{name}_best.mlmodel').eval()
        models[name]=(m,config(m,'cpu',96),net.GermanPrint.load(f'models/{name}_fp16.safetensors'))
    for p,(stem,zones) in enumerate(PAGES.items(),1):
        refs={int(i):normalize(t) for n,i,t in csv.reader(open('kraken-reference.tsv'),delimiter='\t') if int(n)==p}
        for method in sys.argv[1:] or ['manual','none','auto','smooth','uvdoc','cubic']:
            evaluate(p,stem,zones,method,models,refs)
