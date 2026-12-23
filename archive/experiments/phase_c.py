"""Phase C: compare resamplers and line fitting on original grayscale + 10% padding."""
import hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from margin_run import rows
import expc_cnn as cnn

root=Path('tmp/phaseC');root.mkdir(exist_ok=True,parents=True)
base=Path('tmp/binphase')
methods=['Nearest','Bilinear','Bicubic','Lanczos4','Area','Split 512','Split 460','Adaptive fit','Word gaps','Relaxed 512','Relaxed 460']
filters=[cv2.INTER_NEAREST,cv2.INTER_LINEAR,cv2.INTER_CUBIC,cv2.INTER_LANCZOS4,cv2.INTER_AREA]

def slices(img,enh,arm):
    h,w=img.shape;scaled=w*32/h
    if arm in (5,6):
        # Vary only the trigger; preserve the upstream >70 peaks guard.
        threshold=512 if arm==5 else 460
        cut=cnn.split_point(enh,32*750/threshold)
    elif arm in (9,10):
        threshold=512 if arm==9 else 460
        cut=None
        if scaled>=threshold:
            profile=cnn.gaussian_filter1d(enh[:,:,0].sum(axis=0),3)
            peaks=cnn.find_peaks(profile,height=0)[0];margin=int(.06*w)
            center=peaks[(peaks>int(w/2-margin))&(peaks<int(w/2+margin))]
            if len(center):cut=int(center[np.argmax(profile[center])])
    elif arm==8:
        # Search around each midpoint for wide valleys in the ink projection.
        ink=cv2.threshold(cv2.cvtColor(enh,cv2.COLOR_BGR2GRAY),0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
        blank=(ink>0).sum(axis=0)<=int(.025*h)
        edges=np.diff(np.r_[0,blank.astype(int),0]);gaps=list(zip(np.where(edges==1)[0],np.where(edges==-1)[0]))
        def divide(a,b):
            if (b-a)*32<=512*h:return [(a,b)]
            options=[((r-l)/h-1.5*abs((l+r-a-b)/(2*(b-a))),(l+r)//2) for l,r in gaps if r-l>=max(2,.09*h) and a+.25*(b-a)<(l+r)/2<b-.25*(b-a)]
            if not options:return [(a,b)]
            mid=max(options)[1];return divide(a,mid)+divide(mid,b)
        return divide(0,w)
    else:cut=cnn.split_point(enh,32)
    return [(0,cut),(cut,w)] if cut else [(0,w)]

def transform(img,arm):
    n=int(img.shape[0]*.1/2);im=cv2.copyMakeBorder(img,n,n,n,n,cv2.BORDER_CONSTANT,value=255)
    h,w=im.shape;target=min(int(32/h*w),512) or w
    height=min(32,max(1,round(h*512/w))) if arm==7 else 32
    top=(32-height)//2;canvas=np.full((32,512),255,'B')
    # OpenCV INTER_NEAREST is channel-independent. Other filters use RGB as upstream.
    color=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
    canvas[top:top+height,:target]=cv2.resize(color,(target,height),interpolation=filters[arm] if arm<5 else cv2.INTER_NEAREST)[:,:,0]
    return canvas

def main():
    start=time.monotonic();plans={};unique={};baseline=json.loads((base/'B4-10.json').read_text())
    for row in rows:
        k=row['id'];img=cv2.imread(str(base/'raw'/f'{k}.png'),0);enh=cv2.imread(row['path']);plans[k]=[]
        for a in range(11):
            pieces=[]
            for l,r in slices(img,enh,a):
                pix=transform(img[:,l:r],a);digest=hashlib.sha256(pix.tobytes()).hexdigest()
                unique[digest]=pix;pieces.append(dict(key=digest,l=int(l),r=int(r)))
            plans[k].append(pieces)
    (root/'plans.json').write_text(json.dumps(plans))
    # Re-run the baseline and verify identical strings. Share exact normalized tiles only.
    path=Path('models/models_eynollah/model_eynollah_ocr_cnnrnn_20250930')
    model=cnn.tf.saved_model.load(str(path));fn=model.signatures['serving_default']
    cache=root/'predictions.json';result=json.loads(cache.read_text()) if cache.exists() else {}
    pending=list(dict.fromkeys(p['key'] for a in range(11) for k in plans for p in plans[k][a] if p['key'] not in result))
    def infer(ids):
        rgb=np.repeat((np.stack([unique[i] for i in ids])/255.).astype('f')[...,None],3,axis=-1)
        chars,probs=cnn.predict(fn,rgb,rgb)
        return {i:dict(text=b''.join(c for c in row.tolist() if c!=b'[UNK]').decode(),score=float(s)) for i,row,s in zip(ids,chars,probs,strict=True)}
    with ThreadPoolExecutor(8) as pool:
        for pos in range(0,len(pending),64):
            batch=pending[pos:pos+64]
            for d in pool.map(infer,[batch[j:j+8] for j in range(0,len(batch),8)]):result.update(d)
            tmp=cache.with_suffix('.part');tmp.write_text(json.dumps(result,ensure_ascii=False));tmp.replace(cache)
            print(len(result),len(unique),round(time.monotonic()-start,1),flush=True)
    texts={k:[' '.join(result[p['key']]['text'] for p in pieces) for pieces in variants] for k,variants in plans.items()}
    changed=[k for k in texts if texts[k][0]!=baseline[k]['text']];print('baseline differences',changed,flush=True)
    assert not changed
    (root/'texts.json').write_text(json.dumps(texts,ensure_ascii=False))

if __name__=='__main__':main()
