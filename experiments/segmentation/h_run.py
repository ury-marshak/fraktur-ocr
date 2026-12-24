"""Development-only sweep. Reuse exactly identical source windows across experiments."""
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter
import resource
import numpy as np
from PIL import Image
from h0 import ROOT as PILOT, CORPUS, MODELS, environment, load, sha, window
from h1_plan import axis

ROOT=Path('tmp/H')
PATTERNS=('bazar-1888-066','bazar-1888-020','1913-08_page19')


def grid(w,h,nx,ny,px,py):
    return [(x,t,r,b) for t,b in axis(h,ny,py) for x,r in axis(w,nx,px)]


def views(page,w,h,existing,blocks=None):
    arms={}
    for v in existing:
        for name,i,j in v['uses']:
            arms.setdefault(name,[]).append(tuple(v['rect']))
    for name,nx,ny,px,py in [('H2a2',2,1,.6,1),('H2a3',3,1,.4,1),('H2b2',1,2,1,.6),('H2b3',1,3,1,.4),('H2c23',2,3,.6,.4),('H2c32',3,2,.4,.6)]:
        arms[name]=grid(w,h,nx,ny,px,py)
    # Central half, already part of the H1g grid.
    arms['H2d']=arms['H1e']+[arms['H1g'][4]]
    # Two grids of half-page squares. The second is offset by half a stride
    # in both directions; edge windows end at the page (no synthetic borders).
    xs=[0,round(w*.25),round(w*.75),w];ys=[0,round(h*.25),round(h*.75),h]
    arms['H2e']=arms['H1f']+[(x,t,r,b) for t,b in zip(ys,ys[1:]) for x,r in zip(xs,xs[1:])]
    arms['H2f']=arms['H2b2']+arms['H2a2']  # top/bottom + left/right, 60% each
    if page=='bazar-1888-221':
        arms['H3b']=[(0,0,w//2,h),(w//2,0,w,h)]
    if page in PATTERNS:
        arms['H3a']=arms['H1a']
        # Match the frozen floor split even for odd page widths.
        arms['H3b']=[(0,0,w//2,h),(w//2,0,w,h)]
        for k,base in zip('cdefg',['H2a2','H2a3','H1d','H2c32','H1i']):arms['H3'+k]=arms[base]
        arms['H3h']=[(0,round(.78*h),w,h)]
        if blocks:
            for margin in (0.05,.5,1.):
                rects=[]
                for block in blocks[page]:
                    x,t,r,b=block['box'];pad=round(margin*max(r-x,b-t))
                    # Preserve the block and add context against extreme aspect ratios.
                    cx,cy=(x+r)//2,(t+b)//2
                    dx=max((r-x)//2+pad,round((b-t)*.28));dy=max((b-t)//2+pad,round((r-x)*.28))
                    rects.append((max(0,cx-dx),max(0,cy-dy),min(w,cx+dx),min(h,cy+dy)))
                arms[f'H3i{int(margin*100)}']=rects
    return arms


def plan():
    pages=json.loads((PILOT/'schedule.json').read_text())['pages']
    refs=Path(__file__).with_name('h3_reference.json')
    blocks=json.loads(refs.read_text()) if refs.exists() else None
    for page,p in pages.items():
        assert Path(p['file']).parent==Path('development')
        arms=views(page,*p['size'],p.pop('windows'),blocks)
        p['arms']={k:['-'.join(map(str,r)) for r in v] for k,v in arms.items()}
    ROOT.mkdir(exist_ok=True,parents=True)
    temporary=ROOT/'plan.pending'
    temporary.write_text(json.dumps(pages))
    temporary.replace(ROOT/'plan.json')
    print(len(pages),sum(len(set(sum(p['arms'].values(),[]))) for p in pages.values()),'windows per model')


def image(page,info):
    dest=PILOT/f'{page}-levels.png'
    if not dest.exists():
        from fraktur_ocr.enhance import enhance
        src=CORPUS/info['file'];assert sha(src)==info['sha256']
        path=enhance(src,ROOT/'work');path.replace(dest)
    with Image.open(dest) as im:
        assert im.size==tuple(info['size'])
        return im.convert('L')


def run(key,stage):
    pages=json.loads((ROOT/'plan.json').read_text())
    folder=ROOT/key;folder.mkdir(exist_ok=True)
    if key!='prepare':
        predict,meta=load(key)
        (folder/'config.json').write_text(json.dumps(meta))
    for page in sorted(pages,key=lambda p:(p not in PATTERNS,p)):
        p=pages[page]
        if stage=='H3' and 'H3b' not in p['arms']:continue
        if key=='prepare':
            image(page,p);print(page,flush=True);continue
        wanted=list(dict.fromkeys(v for k,vs in p['arms'].items() if stage=='all' or k.startswith(stage) for v in vs))
        file=folder/f'{page}.json'
        data=json.loads(file.read_text()) if file.exists() else {}
        missing=[v for v in wanted if v not in data]
        if not missing:continue
        if not (PILOT/f'{page}-levels.png').exists():raise FileNotFoundError(page)
        im=image(page,p);start=perf_counter()
        for i,v in enumerate(missing):
            rect=list(map(int,v.split('-')))
            result=window(predict,im,rect)
            data[v]=result
            if i%10==9 or i+1==len(missing):
                tmp=file.with_suffix('.part');tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')));tmp.replace(file)
        print(page,len(missing),round(perf_counter()-start,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='worker':run(sys.argv[2],sys.argv[3])
    else:
        stage=sys.argv[1];assert stage in ('H1','H2','H3','all')
        for key in sys.argv[2:]:
            assert key in (*MODELS,'prepare')
            py,env=environment(key)
            with (ROOT/f'{key}-{stage}.log').open('a') as f:
                status=subprocess.run([py,__file__,'worker',key,stage],env=env,stdout=f,stderr=subprocess.STDOUT)
            print(key,status.returncode,flush=True)
            if status.returncode:sys.exit(1)
