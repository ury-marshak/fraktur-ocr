"""Measure baseline shape on annotated regions and estimate regional skew from raw ink."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from kraken_pages import PAGES, root, layout, deskew

out = Path('tmp/geometry')


def group(p,name):
    return 'article' if p==2 and name in ('cap12','upper','lower') else name


def measure(im,lines,p):
    # Trace the middle of the body of each line in narrow windows, mapping the
    # measurement back to source coordinates. Quadratic sag is unsigned and noisy.
    ink = (np.asarray(im)<156).astype(float)
    data = []
    for i,line in enumerate(lines):
        x,y,r,b = line.bbox
        if r-x<500: continue
        xs,ys = [],[]
        for u in np.linspace(x+80,r-80,13):
            mass = ink[y:b,round(u)-80:round(u)+80].sum(1)
            if mass.sum()<250: continue
            xs.append(u)
            ys.append(y+np.average(np.arange(len(mass)),weights=mass))
        if len(xs)<10: continue
        xs,ys = np.array(xs), np.array(ys)
        name = group(p,line.id.rsplit('_',1)[0])
        if name=='article': ys += .021*(xs-im.width*.51)
        u = (xs-xs.mean())/1000
        keep = np.ones(len(xs),bool)
        for _ in range(2):
            fit = np.polyfit(u[keep],ys[keep],2)
            keep = abs(ys-np.polyval(fit,u))<4
            if keep.sum()<7: break
        if keep.sum()<7: continue
        data.append(dict(index=i,zone=name,slope=float(fit[1]/1000),sag_px=float(fit[0]*np.ptp(u)**2/4),
                         x=xs.tolist(),y=np.polyval(fit,u).tolist()))
    return data


def estimate(im,zones,p,*,min_height=180):
    # No manual deskew or line boxes here. Maximize row-projection contrast
    # over independent horizontal windows, retaining the known layout masks.
    scale = im.width/1000
    ink = np.asarray(im)<156
    groups = {}
    for name,top,*bands in zones:
        for l,r,b in bands:
            groups.setdefault(group(p,name),[]).append([round(v*scale) for v in (l,top,r,b)])
            top=b
    params = {}
    for name,rects in groups.items():
        l,t,r,b = min(a[0] for a in rects),min(a[1] for a in rects),max(a[2] for a in rects),max(a[3] for a in rects)
        if b-t<min_height or r-l<440: continue
        mask = np.zeros((b-t,r-l),bool)
        for x,y,x1,y1 in rects: mask[y-t:y1-t,x-l:x1-l]=ink[y:y1,x:x1]
        def tilt(lo,hi):
            y,x=np.nonzero(mask[:,lo:hi]); x=x[::3].astype(float); y=y[::3]
            if len(x)<1800: return None
            x -= x.mean()
            slopes=np.arange(-45,46)*.001
            scores=[]
            for a in slopes:
                proj=np.bincount(np.rint(y+150-x*a).astype(int))
                sm=gaussian_filter1d(proj.astype(float),2.)
                scores.append(np.square(sm-gaussian_filter1d(sm,12.)).sum())
            return float(slopes[np.argmax(scores)])
        w=r-l; a=tilt(0,w)
        if a is None: continue
        left,right=tilt(0,round(.58*w)),tilt(round(.42*w),w)
        q=0.
        if left is not None and right is not None and max(abs(left-a),abs(right-a))<.015:
            q=(right-left)/(.84*w)
        params[name]=dict(slope=a,left=left,right=right,mid=(r+l)/2,quad=q,sag=q*w*w/4)
    return params


if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    for p,(stem,zones) in enumerate(PAGES.items(),1):
        raw=Image.open(root/f'{stem}-levels.png').convert('L')
        params=estimate(raw,zones,p)
        im=deskew(raw.copy(),.021 if p==2 else 0)
        traces=measure(im,list(layout(im,zones)),p)
        (out/f'fit-{p}.json').write_text(json.dumps(dict(params=params,traces=traces),indent=2))
        for name,par in params.items():
            vals=[(d['slope']*1000,d['sag_px']) for d in traces if d['zone']==name]
            print(p,name,len(vals),np.median(vals,axis=0).round(2) if vals else '-',round(par['slope']*1000),round(par['sag'],2))
