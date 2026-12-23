"""Run Phase A on the frozen recognition references. Source kraken-env.sh first."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import cv2

root=Path('tmp/margins');root.mkdir(parents=True,exist_ok=True)
source=Path('tmp/expC')
rows=json.loads((source/'manifest.json').read_text())[:190]
pads={f'A{i}':p for i,p in enumerate((.1,.3,.5,.7,.9),3)}

def write_image(key,arm,img):
    path=root/arm/f'{key}.png';path.parent.mkdir(exist_ok=True)
    assert cv2.imwrite(str(path),img)

def pad_images():
    for row in rows:
        assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
        img=cv2.imread(row['path'],0)
        for arm,p in pads.items():
            n=int(img.shape[0]*p/2)
            write_image(row['id'],arm,cv2.copyMakeBorder(img,n,n,n,n,cv2.BORDER_CONSTANT,value=255))

def records(arm):
    for row in rows:
        path=Path(row['path']) if arm=='A0' else root/arm/(row['id']+'.png')
        yield dict(id=arm+'_'+row['id'],path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def run(model,arms):
    dest=root/('-'.join([model,*arms]));dest.mkdir(exist_ok=True)
    data=[r for a in arms for r in records(a)]
    (dest/'manifest.json').write_text(json.dumps(data))
    if model=='C0':
        from expc_kraken import process
        results={}
        for i in range(0,len(data),190):
            d,t=process(data[i:i+190]);results.update(d);print(i,t,flush=True)
        (dest/'C0.json').write_text(json.dumps(results,ensure_ascii=False))
    else:
        import expc_cnn as cnn
        original=cnn.prepare
        by_path={str(root/a/(r['id']+'.png')):(r['path'],p) for a,p in pads.items() for r in rows}
        def prepare(path,h,w):
            if path not in by_path:return original(path,h,w)
            # Fix both Otsu and split positions BEFORE varying margins. Pad each
            # recognition piece using upstream do_padding_for_ocr's pixel rule.
            src,p=by_path[path];img=cv2.imread(src);n=int(img.shape[0]*p/2)
            bw=cv2.threshold(img[:,:,0],0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1]
            binary=cv2.cvtColor(bw,cv2.COLOR_GRAY2BGR);cut=cnn.split_point(img,h)
            slices=[slice(None,cut),slice(cut,None)] if cut else [slice(None)]
            def scaled(x):return cnn.normalize(cv2.copyMakeBorder(x,n,n,n,n,cv2.BORDER_CONSTANT,value=(255,255,255)),h,w)
            return [(scaled(img[:,s]),scaled(binary[:,s])) for s in slices]
        cnn.prepare=prepare;cnn.ROOT=dest;cnn.WORK=dest
        cnn.run(model)
    output=json.loads((dest/f'{model}.json').read_text());assert len(output)==len(data)
    for a in arms:
        subset={r['id']:output[a+'_'+r['id']] for r in rows}
        (root/f'{model}-{a}.json').write_text(json.dumps(subset,ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='pad':pad_images()
    else:run(sys.argv[1],sys.argv[2:])
