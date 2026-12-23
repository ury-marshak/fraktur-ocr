"""Freeze A0 geometry, including the line mask and geometric resampling, for B0–B5."""
from margin_polygons import (rows, wanted, layout_root, components, crop, PAGES, zones6,
                             kraken, Image, patch, segments, regions, estimate, warp, group, ocro)
import cv2,json,sys
import numpy as np
from pathlib import Path

base=Path('tmp/binphase')

def store(key,page,gray,box,mask,op,**kw):
    l,t,r,b=box
    data=dict(box=box,mask=mask,op=op,**kw)
    pix=apply(gray,data,False)
    assert np.array_equal(pix,cv2.imread(wanted[key]['path'],0)),key
    np.savez_compressed(base/'maps'/f'{key}.npz',**data)

def apply(gray,d,binary):
    l,t,r,b=d['box'];kind=cv2.INTER_NEAREST if binary else cv2.INTER_CUBIC
    if d['op']=='warp':
        pix=cv2.remap(gray,d['xx'],d['yy'],kind,borderValue=255)
        pix[d['mask']==0]=255
    else:
        pix=gray[t:b,l:r].copy();pix[d['mask']==0]=255
        pix=cv2.warpAffine(pix,d['matrix'],(r-l,b-t),flags=kind,borderValue=255)
        x,y,u,v=d['clip'];pix=pix[y:v,x:u]
    return pix

def heldout(f):
    year=f.name[:4];folder=layout_root/year;gray=cv2.imread(str(f),0)
    cc,stats,lines=components(cv2.imread(str(folder/'lines.png'),0),cv2.imread(str(layout_root/'B3'/f'{year}.png'),-1))
    sx=gray.shape[1]/cc.shape[1];sy=gray.shape[0]/cc.shape[0];i=0
    for rid,g in lines:
        c=crop(gray,cc,stats,g)
        if c is None:continue
        k=f'{year}_{i:03}';i+=1
        if k not in wanted:continue
        a=stats[list(g)];x,y=np.maximum(0,a[:,:2].min(0)-5);r,b=(a[:,:2]+a[:,2:4]).max(0)+5
        r=min(r,cc.shape[1]);b=min(b,cc.shape[0]);sl=cc[y:b,x:r];own=np.isin(sl,g)
        l,t,u,v=round(x*sx),round(y*sy),round(r*sx),round(b*sy)
        mask=cv2.dilate(own.astype('B'),np.ones((7,7),'B'));mask[(sl!=0)&~own]=0
        mask=cv2.resize(mask,(u-l,v-t),interpolation=cv2.INTER_NEAREST)
        slope=0.
        if r-x>90:
            yy,xx=np.nonzero(own);dx=xx-xx.mean();slope=float(np.clip(dx@(yy-yy.mean())/(dx@dx),-.045,.045))
        mat=np.float32([[1,0,0],[-slope,1,slope*(u-l)/2]])
        store(k,year,gray,(l,t,u,v),mask,'affine',matrix=mat,clip=np.array(c[0])-[l,t,l,t])

def initial(p,raw,zones):
    folder=Path(f'tmp/lines/joined-{p}');old=json.loads((folder/'results.json').read_text())
    params=estimate(raw,zones,p,min_height=60);im,forward=warp(raw,p,'auto',params,zones)
    neural=cv2.resize(cv2.imread(str(folder/'mask.png'),0),im.size,interpolation=cv2.INTER_NEAREST)
    spread=ocro.morph.spread_labels;groups=[]
    def capture(cc,*args,**kw):
        labels=spread(cc,*args,**kw);groups.append(labels);return labels
    with patch.object(ocro.morph,'spread_labels',capture):items=segments(im,zones,[],'joined',neural)
    assert [list(l.bbox) for l,_ in items]==[d['bbox'] for d in old['detections']]
    selected={r['matched']:r['id'] for r in old['rows'] if r['id'] in wanted}
    it=iter(groups);gray=np.asarray(raw)
    for name,x,y,block in regions(im,zones):
        indices=[i for i,(line,_) in enumerate(items) if line.id.rsplit('_',1)[0]==name]
        if not indices:continue
        labels=next(it)*(block<156);h,w=block.shape
        for j,sl in enumerate(ocro.morph.find_objects(labels),1):
            if sl is None:continue
            sy,sx=sl;l,t,r,b=max(0,sx.start-2),max(0,sy.start-2),min(w,sx.stop+2),min(h,sy.stop+2)
            box=(x+l,y+t,x+r,y+b);idx,=[i for i in indices if tuple(items[i][0].bbox)==box]
            if idx not in selected:continue
            lab=labels[t:b,l:r];pix=block[t:b,l:r]
            foreign=((lab!=0)&(lab!=j))|((lab==0)&(pix<156))
            mask=~((cv2.dilate(foreign.astype('B'),np.ones((3,3),'B'))>0)&(lab!=j))
            allowed=np.zeros((h,w),'B');top=y
            for left,right,bottom in next(z[2:] for z in zones if z[0]==name):
                a,d,c=[round(v*im.width/1000) for v in (left,right,bottom)];allowed[top-y:c-y,a-x:d-x]=1;top=c
            mask &= allowed[t:b,l:r].astype(bool)
            xx,yy=np.meshgrid(np.arange(x+l,x+r,dtype='f'),np.arange(y+t,y+b,dtype='f'))
            dy=-forward(group(p,name),xx,np.zeros_like(xx))[1]
            store(selected[idx],p,gray,box,mask,'warp',xx=xx,yy=(yy+dy).astype('f'))

def pages():
    sources={str(i):Path(stem+'.jpeg') for i,stem in enumerate(PAGES,1)}
    sources['6']=next(Path('../load-wasche/data/1896').glob('*1896-04*/page06.jpg'))
    sources.update({f.name[:4]:f for f in Path('tmp/test-samples').glob('*.jpg')})
    return sources

if __name__=='__main__':
    for d in ['maps','raw','pages']:(base/d).mkdir(parents=True,exist_ok=True)
    for p,(stem,zones) in enumerate(PAGES.items(),1):initial(p,Image.open(kraken/f'{stem}-levels.png').convert('L'),zones)
    initial(6,Image.open('tmp/page06/page06-levels.png').convert('L'),zones6)
    for f in sorted(Path('tmp/heldout').glob('*-levels.png')):heldout(f)
    files=pages();assert set(files)=={r['page'] for r in rows}
    for page,path in files.items():
        raw=np.asarray(Image.open(path).convert('L'))
        assert cv2.imwrite(str(base/'pages'/f'{page}.png'),raw)
        for row in rows:
            if row['page']!=page:continue
            key=row['id']
            with np.load(base/'maps'/f'{key}.npz') as d:pix=apply(raw,d,False)
            assert pix.shape==cv2.imread(row['path'],0).shape and cv2.imwrite(str(base/'raw'/f'{key}.png'),pix)
    print('Verified 190 enhanced crops; original grayscale mapped.')
