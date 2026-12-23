"""B1/B2: standalone Eynollah early and full model variants on the same scans."""
import sys,time
from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import skeletonize
from eynollah_lines import starts,predict


def runtime():
    # Only the reference path needs ONNX Runtime.
    sys.path.insert(0, 'tmp/line-search/runtime')
    try:
        import onnxruntime
        return onnxruntime
    finally:
        sys.path.pop(0)


root=Path('tmp/expB')
files=sorted(Path('tmp/heldout').glob('*-levels.png'))


def labels(mask):
    _,cc,stats,_=cv2.connectedComponentsWithStats(mask.astype('B'))
    keep=[i for i,(x,y,w,h,area) in enumerate(stats) if i and area>=160 and w>=12 and h>=6]
    # Deterministic geometric order, not the Eynollah reading-order model.
    keep.sort(key=lambda i:(stats[i,1]//30,stats[i,0]))
    ids=np.zeros(len(stats),np.uint16)
    ids[keep]=np.arange(1,len(keep)+1)
    return ids[cc]


def infer(model,gray,kind):
    inp=model.get_inputs()[0]
    return region_mask(gray, kind, inp.shape[1:3], lambda tile: model.run(None, {inp.name: tile[None]})[0][0])


def region_mask(gray, kind, size, predict_tile):
    h, w = size
    width=max(1200,w);height=round(gray.shape[0]*width/gray.shape[1])
    im=cv2.resize(gray,(width,height),interpolation=cv2.INTER_AREA)
    weights=np.zeros(im.shape,'f');scores=None
    window=np.maximum(.001,np.outer(np.hanning(h),np.hanning(w))).astype('f')
    for y in starts(height,h):
        for x in starts(width,w):
            rect=np.s_[y:y+h,x:x+w]
            tile=cv2.cvtColor(im[rect],cv2.COLOR_GRAY2RGB).astype('f')/255
            pred=predict_tile(tile)
            if scores is None:scores=np.zeros((*im.shape,pred.shape[-1]),'f')
            scores[rect]+=pred*window[:,:,None];weights[rect]+=window
    scores/=weights[:,:,None]
    assert np.allclose(scores.sum(2),1,atol=.001)
    classes=scores.argmax(2)
    if kind=='main':
        border=skeletonize(scores[:,:,4]>=.1).astype('B')
        mask=(classes==1)&(cv2.dilate(border,np.ones((3,3),'B'))==0)
    else:mask=np.isin(classes,[1,2,3])
    return cv2.resize(mask.astype('B'),(2000,round(gray.shape[0]*2000/gray.shape[1])),interpolation=cv2.INTER_NEAREST)


if __name__=='__main__':
    ort = runtime()
    cv2.setNumThreads(2)
    for kind,arm in [('main','B1'),('full','B2')]:
        path=Path(f'models/eynollah-{kind}.onnx')
        for _ in range(600):
            if path.exists() and path.stat().st_size>149000000:break
            time.sleep(1)
        opts=ort.SessionOptions();opts.intra_op_num_threads=5
        model=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        print(kind,model.get_inputs()[0].shape,model.get_outputs()[0].shape,flush=True)
        (root/arm).mkdir(exist_ok=True,parents=True)
        for f in files:
            t=time.perf_counter();year=f.name[:4];folder=root/year;folder.mkdir(exist_ok=True)
            gray=cv2.imread(str(f),0)
            if not (folder/'lines.png').exists():
                from PIL import Image
                predict(Image.fromarray(gray),folder);(folder/'mask.png').rename(folder/'lines.png')
            mask=infer(model,gray,kind);cc=labels(mask)
            assert cv2.imwrite(str(folder/f'{kind}.png'),mask*255)
            assert cv2.imwrite(str(root/arm/f'{year}.png'),cc)
            print(year,arm,cc.max(),round(mask.mean(),3),round(time.perf_counter()-t,2),flush=True)
