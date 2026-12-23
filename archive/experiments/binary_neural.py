"""Eynollah do_prediction tiling on original pages, skipping only irrelevant tiles."""
import sys,math,time
from binary_crops import base,apply,rows,cv2,np,Path
sys.path.insert(0,'tmp/line-search/runtime')
import onnxruntime as ort


def infer(session,gray,needed):
    inp=session.get_inputs()[0];_,h,w,_=inp.shape;H,W=gray.shape
    margin=int(.1*h);m=margin*2
    window=1/(1+np.exp(5-5*np.arange(m)/margin))
    def axis(length,tile):
        step=tile-m;count=math.ceil((length-m)/step)
        for i in range(count):
            start=min(i*step,length-tile);offset=i*step-start
            atten=np.ones(tile-offset)
            if i:atten[:m]=window
            if i<count-1:atten[-m:]=1-window
            yield start,offset,atten
    jobs=[]
    for x,dx,wx in axis(W,w):
        for y,dy,wy in axis(H,h):
            if needed[y+dy:y+h,x+dx:x+w].any():jobs.append((x,y,dx,dy,wx,wy))
    pred=np.zeros((H,W,2),float)
    for start in range(0,len(jobs),5):
        batch=jobs[start:start+5]
        a=np.stack([gray[y:y+h,x:x+w] for x,y,*_ in batch])
        rgb=np.repeat((a/255.).astype(np.float16)[...,None],3,axis=3).astype('f')
        values=session.run(None,{inp.name:rgb})[0]
        for tile,(x,y,dx,dy,wx,wy) in zip(values,batch,strict=True):
            part=tile[dy:,dx:];part*=wy[:,None,None];part*=wx[None,:,None]
            pred[y+dy:y+h,x+dx:x+w]+=part
    assert np.allclose(pred[needed].sum(1),1,atol=.002)
    return ((pred[:,:,0]>=pred[:,:,1])*255).astype('B'),len(jobs)

if __name__=='__main__':
    dest=base/'neural';dest.mkdir(exist_ok=True)
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.log_severity_level=3
    session=ort.InferenceSession('models/eynollah-binarization_20210425.onnx',opts,providers=['CPUExecutionProvider'])
    for page in dict.fromkeys(r['page'] for r in rows):
        ids=[r['id'] for r in rows if r['page']==page];start=time.monotonic()
        gray=cv2.imread(str(base/'pages'/f'{page}.png'),0);needed=np.zeros(gray.shape,bool)
        for key in ids:
            with np.load(base/'maps'/f'{key}.npz') as d:
                l,t,r,b=d['box']
                if d['op']=='warp':t=int(np.floor(d['yy'].min()));b=int(np.ceil(d['yy'].max()))+1
                needed[max(0,t-1):b+1,max(0,l-1):r+1]=True
        binary,count=infer(session,gray,needed)
        for key in ids:
            with np.load(base/'maps'/f'{key}.npz') as d:pix=apply(binary,d,True)
            assert np.isin(pix,[0,255]).all() and pix.min()==0 and pix.max()==255,key
            assert cv2.imwrite(str(dest/f'{key}.png'),pix)
        print(page,len(ids),count,round(time.monotonic()-start,2),flush=True)
