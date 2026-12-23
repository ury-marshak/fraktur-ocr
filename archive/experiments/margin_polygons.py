"""Recover the exact neural component groups associated with Experiment C lines."""
from margin_run import rows,root,write_image,json,cv2,np,Path
from benchmark_layout import components,crop,root as layout_root
from benchmark_lines import regions,segments,ocro,warp,estimate,PAGES,zones6,Image,root as kraken
from geometry_fit import group
from unittest.mock import patch

wanted={r['id']:r for r in rows};seen=set()

def save(key,arm,pix,mask):
    y,x=np.nonzero(mask);assert len(x)>0
    data=np.where(mask,pix,255).astype('B')[y.min():y.max()+1,x.min():x.max()+1]
    write_image(key,arm,data);seen.add((key,arm))

def heldout(f):
    year=f.name[:4];folder=layout_root/year;gray=cv2.imread(str(f),0)
    cc,stats,lines=components(cv2.imread(str(folder/'lines.png'),0),cv2.imread(str(layout_root/'B3'/f'{year}.png'),-1))
    sx=gray.shape[1]/cc.shape[1];sy=gray.shape[0]/cc.shape[0];i=0
    for rid,g in lines:
        c=crop(gray,cc,stats,g)
        if c is None:continue
        k=f'{year}_{i:03}';i+=1
        if k not in wanted:continue
        assert np.array_equal(np.asarray(c[1]),cv2.imread(wanted[k]['path'],0))
        a=stats[list(g)];x,y=np.maximum(0,a[:,:2].min(0)-5);r,b=(a[:,:2]+a[:,2:4]).max(0)+5
        r=min(r,cc.shape[1]);b=min(b,cc.shape[0]);own=np.isin(cc[y:b,x:r],g)
        l,t,u,v=round(x*sx),round(y*sy),round(r*sx),round(b*sy)
        mask=cv2.resize(own.astype('B'),(u-l,v-t),interpolation=cv2.INTER_NEAREST)
        pix=gray[t:v,l:u];save(k,'A1',pix,mask)
        slope=0.
        if r-x>90:
            yy,xx=np.nonzero(own);dx=xx-xx.mean();slope=float(np.clip(dx@(yy-yy.mean())/(dx@dx),-.045,.045))
        mat=np.float32([[1,0,0],[-slope,1,slope*(u-l)/2]])
        save(k,'A2',cv2.warpAffine(pix,mat,(u-l,v-t),flags=cv2.INTER_CUBIC,borderValue=255),
             cv2.warpAffine(mask,mat,(u-l,v-t),flags=cv2.INTER_NEAREST))

def initial(p,raw,zones):
    folder=Path(f'tmp/lines/joined-{p}');old=json.loads((folder/'results.json').read_text())
    params=estimate(raw,zones,p,min_height=60);im,forward=warp(raw,p,'auto',params,zones)
    neural=cv2.resize(cv2.imread(str(folder/'mask.png'),0),im.size,interpolation=cv2.INTER_NEAREST)
    # Intercept the joined component labels just before ink assignment.
    spread=ocro.morph.spread_labels;groups=[]
    def capture(cc,*args,**kw):
        groups.append(cc.copy());return spread(cc,*args,**kw)
    with patch.object(ocro.morph,'spread_labels',capture):items=segments(im,zones,[],'joined',neural)
    assert [list(l.bbox) for l,_ in items]==[d['bbox'] for d in old['detections']]
    masks={};it=iter(groups)
    for name,x,y,block in regions(im,zones):
        indices=[i for i,(line,_) in enumerate(items) if line.id.rsplit('_',1)[0]==name]
        if not indices:continue
        cc=next(it);assert cc.shape==block.shape
        labels=spread(cc,maxdist=6)*(block<156)
        for j,sl in enumerate(ocro.morph.find_objects(labels),1):
            if sl is None:continue
            sy,sx=sl;h,w=block.shape
            box=(x+max(0,sx.start-2),y+max(0,sy.start-2),x+min(w,sx.stop+2),y+min(h,sy.stop+2))
            idx,=[i for i in indices if tuple(items[i][0].bbox)==box]
            masks[idx]=(name,x,y,cc,j)
    gray=np.asarray(raw)
    for row in old['rows']:
        k=row['id']
        if k not in wanted:continue
        i=row['matched'];assert np.array_equal(np.asarray(items[i][1]),cv2.imread(wanted[k]['path'],0))
        name,x,y,cc,j=masks[i];mask=(cc==j).astype('B');h,w=mask.shape
        save(k,'A2',np.asarray(im)[y:y+h,x:x+w],mask)
        # Map the saved deskewed mask back to the original enhanced scan.
        xx=np.arange(x,x+w,dtype='f');shift=-forward(group(p,name),xx,np.zeros_like(xx))[1]
        yy,xx=np.nonzero(mask);yy=y+yy+np.rint(shift[xx]).astype(int);xx+=x
        t,b=yy.min(),yy.max()+1;l,r=xx.min(),xx.max()+1
        rawmask=np.zeros((b-t,r-l),'B');rawmask[yy-t,xx-l]=1
        save(k,'A1',gray[t:b,l:r],rawmask)

if __name__=='__main__':
    for p,(stem,zones) in enumerate(PAGES.items(),1):initial(p,Image.open(kraken/f'{stem}-levels.png').convert('L'),zones)
    initial(6,Image.open('tmp/page06/page06-levels.png').convert('L'),zones6)
    for f in sorted(Path('tmp/heldout').glob('*-levels.png')):heldout(f)
    assert len(seen)==380;print('Verified all 190 A0 crops; recovered 380 masked crops')
