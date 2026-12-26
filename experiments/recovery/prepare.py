"""M5: physical line recovery and paragraph-boundary probes on frozen scans."""
from pathlib import Path
import json
import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d
from experiments.folio.trace_gaps import overlap

OUT=Path('tmp/recovery')
L=Path('tmp/phase-l')
M=Path('tmp/phase-m')


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=1))


def evidence(n):
    root=Path('tmp/bonn_layout')
    seg=peaks=None
    if (root/f'{n}-layout.png').exists():
        seg=np.array(Image.open(root/f'{n}-layout.png'))
        base=np.array(Image.open(root/f'{n}-base.png'))
        peaks=(base>=128)&(base==maximum_filter1d(base,5,axis=0))
    path=Path(f'tmp/multiview/heron{n}.json')
    tiles=read(path) if path.exists() else None
    boxes=read(Path(f'tmp/folio/page{n}-links.json'))['boxes']
    def probe(box):
        x,y,r,b=box
        cx,cy=(x+r)//2,(y+b)//2
        heron=None
        if tiles is not None:
            heron=False
            for tile in tiles:
                a,t,_,_=tile['window']
                for region in tile['regions']:
                    l,h,u,v=region['bbox']
                    if region['label'] not in ('picture','table','image') and l<=cx-a<u and h<=cy-t<v:
                        heron=True
        bonn=None
        if seg is not None:
            strip=peaks[y//2:(b+1)//2,x//2:(r+1)//2]
            bonn=bool(seg[cy,cx] in (1,3,4,5,9) and strip.any(axis=0).mean()>=.5)
        return dict(folio=[i for i,z in enumerate(boxes) if overlap(box,z)],bonn=bonn,heron=heron)
    return probe


def neighbors(box, admitted):
    x,y,r,b=box
    out=[]
    for row in admitted:
        a,t,c,d=row['box']
        if min(r,c)-max(a,x)<.45*min(c-a,r-x):continue
        delta=(t+d-y-b)/2/max(d-t,b-y)
        if .45<=abs(delta)<=2.8:out.append((delta,row))
    return [min((row for delta,row in out if delta*sign>0),key=lambda l:abs(l['box'][1]-y),default=None) for sign in (-1,1)]


def job(jobs,kind,state):
    name=kind+'-'+hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()[:24]
    jobs[name]=state
    return name


def main():
    OUT.mkdir(exist_ok=True)
    jobs={}
    for f in sorted(L.glob('page*/trace.json')):
        n=f.parent.name[-2:]
        lines=read(f)['lines']
        flags=read(f.parent/'l3-eligibility.json')
        accepted=[l for l in lines if flags[str(l['id'])]['prose']]
        probe=evidence(n)
        candidates=[]
        for row in lines:
            i=row['id']
            if flags[str(i)]['prose']:continue
            ev=probe(row['box'])
            above,below=neighbors(row['box'],accepted)
            state=dict(readings=row['normalized'],above=above and above['text'][-100:],below=below and below['text'][:100])
            length=max(sum(c.isalnum() for c in t) for t in row['normalized'].values())
            key=job(jobs,'print',state) if length>=2 or (length and (above or below)) else None
            candidates.append(dict(id=i,box=row['box'],key=key,near=[l['id'] for l in (above,below) if l],**ev))
        doc=read(M/f.parent.name/'reading.json')
        pairs=[]
        for a,b in zip(doc['passages'],doc['passages'][1:]):
            key=job(jobs,'pair',dict(left=a['text'][-380:],right=b['text'][:380]))
            pairs.append(dict(left=a['lines'][-1],right=b['lines'][0],key=key))
        save(OUT/f'{n}.json',dict(candidates=candidates,pairs=pairs))
        print(n,len(candidates),len(pairs))
    for old in OUT.glob('jobs-*.json'):old.unlink()
    items=list(jobs.items())
    for i in range(0,len(items),40):save(OUT/f'jobs-{i//40:02}.json',dict(items[i:i+40]))
    print(len(jobs))


if __name__=='__main__':main()
