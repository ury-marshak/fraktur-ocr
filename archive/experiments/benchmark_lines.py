"""Experiment A: compare line detectors inside fixed regions. See LINE_EXPERIMENT.md."""
import json,sys
from functools import cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
from kraken import pageseg as ocro
from scipy.optimize import linear_sum_assignment
from benchmark_geometry import warp,layout
from geometry_fit import estimate
from kraken_pages import PAGES,root,BBoxLine
from ocr_page06 import zones as zones6
from benchmark_resolution import inputs,page,norm,Levenshtein,net,mx,bench,config,RecognitionTaskModel

out=Path('tmp/lines');src=Path('tmp/line-search')


@cache
def load_cis():
    # OCR-D CIS uses a removed NumPy alias as a default argument at import.
    sys.path.insert(0,str(src))
    with patch('builtins.NaN',np.nan,create=True):
        from cislib import morph
    return morph


def regions(raw,zones):
    scale=raw.width/1000
    for name,top,*bands in zones:
        l=min(b[0] for b in bands);r=max(b[1] for b in bands)
        x,y,u,v=[round(z*scale) for z in (l,top,r,bands[-1][-1])]
        block=np.full((v-y,u-x),255,'B')
        for a,b,c in bands:
            ll,t,rr,bt=[round(z*scale) for z in (a,top,b,c)]
            block[t-y:bt-y,ll-x:rr-x]=np.asarray(raw.crop((ll,t,rr,bt)))
            top=c
        yield name,x,y,block


def gradients(ink):
    binary=ink.astype('i');scale=ocro.estimate_scale(binary)
    if not np.isfinite(scale):return np.zeros_like(binary)
    bottom,top,boxes=ocro.compute_gradmaps(binary,scale)
    seeds=ocro.compute_line_seeds(binary,bottom,top,np.zeros_like(binary),scale)
    labels=ocro.morph.propagate_labels(boxes,seeds,conflict=0)
    spread=ocro.morph.spread_labels(seeds,maxdist=scale)
    labels=np.where(labels>0,labels,spread)*binary
    keep=[obj.label for obj in ocro.compute_lines(labels,scale)]
    return np.where(np.isin(labels,keep),labels,0).astype('i')


def segments(im,zones,lines,method,neural=None):
    if method in ('projection','deskew'):
        return [(line,im.crop(line.bbox)) for line in lines]
    result=[]
    for name,x,y,block in regions(im,zones):
        h,w=block.shape;ink=block<156
        original=[l for l in lines if l.id.rsplit('_',1)[0]==name]
        if method=='ocropus':
            labels=gradients(ink)
        elif method in ('eynollah','joined'):
            # Clip to the zone polygon, not dilated ink: spaces between words
            # are essential connections in the neural line mask.
            mask=np.zeros_like(block)
            scale=im.width/1000
            top=y
            for left,right,bottom in next(z[2:] for z in zones if z[0]==name):
                a,b,c=[round(v*scale) for v in (left,right,bottom)]
                mask[top-y:c-y,a-x:b-x]=neural[top:c,a:b]
                top=c
            _,cc,stats,_=cv2.connectedComponentsWithStats(mask)
            keep=np.flatnonzero((stats[:,2]>=32)&(stats[:,3]>=10)&(stats[:,4]>=250))
            cc[~np.isin(cc,keep)]=0
            if method=='joined':
                # Reunite horizontally separated fragments in the same line band.
                groups=np.arange(len(stats),dtype='i')
                foreground=keep[keep!=0]
                for i in foreground:
                    a,t,wi,hi,_=stats[i]
                    for j in foreground[foreground<i]:
                        b,u,wj,hj,_=stats[j]
                        if min(t+hi,u+hj)-max(t,u)<.6*max(hi,hj):continue
                        if min(a+wi,b+wj)-max(a,b)>.1*min(wi,wj):continue
                        groups[groups==groups[i]]=groups[j]
                cc=groups[cc]
            labels=ocro.morph.spread_labels(cc,maxdist=6)*ink if cc.any() else cc
        else:
            seeds=np.zeros_like(block,dtype='i')
            for j,line in enumerate(original,1):
                l,t,r,b=line.bbox;seeds[t-y:b-y,l-x:r-x]=j
            labels=load_cis().propagate_labels_majority(ink.astype('B'),seeds)
        items=[]
        for j,sl in enumerate(ocro.morph.find_objects(labels),1):
            if sl is None:continue
            sy,sx=sl
            l,t,r,b=max(0,sx.start-2),max(0,sy.start-2),min(w,sx.stop+2),min(h,sy.stop+2)
            if method=='ccomps':
                # Keep the original margins, extending only for reassigned ink.
                a,c,d,e=original[j-1].bbox
                l,t,r,b=min(l,a-x),min(t,c-y),max(r,d-x),max(b,e-y)
            lab=labels[t:b,l:r];pix=block[t:b,l:r].copy()
            foreign=((lab!=0)&(lab!=j))|((lab==0)&(pix<156))
            erase=cv2.dilate(foreign.astype('B'),np.ones((3,3),'B'))>0
            pix[erase & (lab!=j)]=255
            items.append(((x+l,y+t,x+r,y+b),Image.fromarray(pix)))
        for i,(box,crop) in enumerate(sorted(items,key=lambda item:sum(item[0][1::2])),1):
            result.append((BBoxLine(id=f'{name}_{i}',bbox=box),crop))
    return result


def align(before,after):
    cost=np.full((len(before),len(after)),1000.)
    for i,a in enumerate(before):
        l,t,r,b=a.bbox
        for j,z in enumerate(after):
            if a.id.rsplit('_',1)[0]!=z.id.rsplit('_',1)[0]:continue
            x,y,u,v=z.bbox
            overlap=(min(r,u)-max(l,x))/max(r-l,u-x)
            dist=abs(t+b-y-v)/(2*(b-t))
            if overlap>=.25 and dist<.65: cost[i,j]=dist+.25*(1-overlap)
    return {int(i):int(j) for i,j in zip(*linear_sum_assignment(cost)) if cost[i,j]<1}


def recognize(items,model,cfg,engine):
    canvas=Image.new('L',(max(c.width for _,c in items),sum(c.height for _,c in items)),255)
    boxes=[];y=0
    for line,c in items:
        canvas.paste(c,(0,y));boxes.append(BBoxLine(id=line.id,bbox=(0,y,c.width,y+c.height)));y+=c.height
    return bench.run('resize',page(canvas,boxes),model,cfg,engine,allow_blank=True)[0]


def evaluate(p,raw,zones,keys,refs,methods,ocr):
    spacing=6.0 if p==6 else 7.6
    refkeys=set(keys)&refs.keys()
    initial=perf_counter()
    params=estimate(raw,zones,p)
    orig,_=warp(raw,p,'auto',params,zones)
    baseline=list(layout(orig,zones,min_spacing=spacing))
    assert len(keys)==len(baseline)
    for method in methods:
        folder=out/f'{method}-{p}';folder.mkdir(parents=True,exist_ok=True)
        start=perf_counter();neural=None
        if method=='projection':im=orig;lines=baseline;start=initial
        else:
            im,_=warp(raw,p,'auto',estimate(raw,zones,p,min_height=60),zones)
            lines=list(layout(im,zones,min_spacing=spacing)) if method in ('deskew','ccomps','guarded') else []
        if method in ('eynollah','joined'):
            from eynollah_lines import predict
            neural=predict(im,folder)
        items=segments(im,zones,lines,'ccomps' if method=='guarded' else method,neural)
        if method=='guarded':
            safe=[]
            for name,*_ in zones:
                old=[l for l in baseline if l.id.rsplit('_',1)[0]==name]
                new=[item for item in items if item[0].id.rsplit('_',1)[0]==name]
                if len(align(old,[l for l,_ in new]))!=len(old) or len(new)!=len(old):
                    new=[(l,orig.crop(l.bbox)) for l in old]
                safe.extend(new)
            items=safe
        segment_time=perf_counter()-start if method!='projection' or method==methods[0] else None
        mapping=align(baseline,[x for x,_ in items]);texts=recognize(items,*ocr)
        rows=[]
        for i,k in enumerate(keys):
            j=mapping.get(i);s=texts[j] if j is not None else ''
            if k in refkeys and j is not None:items[j][1].save(folder/f'{k}.png')
            rows.append(dict(id=k,zone=baseline[i].id,matched=j,text=s,ref=refs.get(k),edits=Levenshtein.distance(norm(s),norm(refs[k])) if k in refs else None))
        stat=dict(method=method,page=p,detected=len(items),matched=len(mapping),extra=len(items)-len(mapping),
                  missing_refs=sum(r['matched'] is None and r['ref'] is not None for r in rows),
                  edits=sum(r['edits'] or 0 for r in rows),
                  caption_edits=sum(r['edits'] or 0 for r in rows if r['zone'].startswith('cap')),
                  seg_s=round(segment_time,3) if segment_time is not None else None)
        print(stat,flush=True)
        (folder/'results.json').write_text(json.dumps(dict(summary=stat,rows=rows,detections=[dict(id=l.id,bbox=l.bbox,text=s) for (l,c),s in zip(items,texts,strict=True)]),ensure_ascii=False,indent=2))


if __name__=='__main__':
    choices=['projection','deskew','ocropus','ccomps','eynollah','joined','guarded']
    methods=sys.argv[1:] or choices
    if set(methods)-set(choices):raise ValueError(methods)
    mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    ocr=(model,config(model,'cpu',96),net.GermanPrint.load('models/german_print_fp16.safetensors'))
    _,_,ids,refs,_=inputs()
    evaluate(6,Image.open('tmp/page06/page06-levels.png').convert('L'),zones6,ids[:156],refs,methods,ocr)
    for p,(stem,zones) in enumerate(PAGES.items(),1):
        raw=Image.open(root/f'{stem}-levels.png').convert('L')
        previous=json.loads((Path('tmp/geometry')/f'auto-{p}'/'german_print-resize.json').read_text())
        evaluate(p,raw,zones,[f'anno{p}_{i}' for i in range(len(previous))],refs,methods,ocr)
