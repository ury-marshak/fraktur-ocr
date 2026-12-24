"""Six isolated layout adapters. Run from project root with kraken-env.sh and PYTHONPATH=."""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path('tmp/H0')
CORPUS = Path('tmp/corpus60')
OTHER = Path('../enhance-pulp-pages-curves').resolve()
SHARE = OTHER/'.venv/share'
REF = Path(__file__).with_name('h0_reference.json')
MODELS = ('heron', 'historic', 'v8', 'ds', 'dl', 'eynollah')
Image.MAX_IMAGE_PIXELS = 120_000_000


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_assets():
    # Keep development and held-out data separate, even for future window runs.
    with (CORPUS/'development.tsv').open() as f:
        dev = {Path(r['file']).stem:r for r in csv.DictReader(f, delimiter='\t')}
    refs = json.loads(REF.read_text())
    assert refs.keys() <= dev.keys()
    return refs, dev


def prepare():
    from fraktur_ocr.enhance import enhance
    refs, dev = check_assets()
    ROOT.mkdir(exist_ok=True, parents=True)
    for page in refs:
        src = CORPUS/dev[page]['file']
        assert sha(src) == dev[page]['sha256']
        dest = ROOT/f'{page}-levels.png'
        if not dest.exists():
            enhance(src, ROOT)
    (ROOT/'reference.sha256').write_text(sha(REF)+'\n')


def load(key):
    if key=='heron':
        sys.path.insert(0,str(OTHER/'src'))
        import pulp_layout
        cfg=json.loads((SHARE/'docling-heron/coreml/coreml_config.json').read_text())
        names=cfg['id2label']
        pulp_layout._heron()
        def predict(im):
            return [(names[str(i)],s,b,None) for i,s,b in pulp_layout.detect(im)['detections']]
        return predict,dict(engine='Core ML CPU_AND_GPU',size=640,threshold=.4,labels=names)
    if key in ('v8','historic'):
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(4)
        path=SHARE/('yolov8s-doclaynet/yolov8s-doclaynet.pt' if key=='v8' else 'historic-newspaper-illustrations-yolo11n/yolo11n.pt')
        model=YOLO(str(path))
        size=int(model.overrides.get('imgsz',640))
        def predict(im):
            result=model.predict(im.convert('RGB'),device='cpu',imgsz=size,rect=False,conf=.2,verbose=False,save=False)[0]
            return [(model.names[int(c)],float(s),box,None) for *box,s,c in result.boxes.data.tolist()]
        return predict,dict(engine='Ultralytics CPU',size=size,threshold=.2,labels=model.names,sha256=sha(path))
    if key in ('ds','dl'):
        # Same offline import shims and YOLOv10 export head as experiment B4.
        from archive.experiments.b4_regions import torch,cv2
        torch.set_num_threads(4)
        size=1024 if key=='ds' else 1120
        path=Path('tmp/expB/B4/model.pt') if key=='ds' else SHARE/'doclayout/weights/doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt'
        model=torch.load(path,map_location='cpu',weights_only=False)['model'].float().eval()
        head=model.model[-1]
        head.export,head.format,head.max_det=True,'onnx',300
        @torch.inference_mode()
        def predict(im):
            w,h=im.size
            scale=size/max(w,h);rw,rh=round(w*scale),round(h*scale)
            x,y=(size-rw)//2,(size-rh)//2
            canvas=np.full((size,size),114,np.uint8)
            canvas[y:y+rh,x:x+rw]=cv2.resize(np.asarray(im),(rw,rh))
            tensor=torch.from_numpy(cv2.dnn.blobFromImage(cv2.cvtColor(canvas,cv2.COLOR_GRAY2RGB),1/255))
            return [(model.names[int(c)],float(s),[(l-x)*w/rw,(t-y)*h/rh,(r-x)*w/rw,(b-y)*h/rh],None)
                    for l,t,r,b,s,c in model(tensor)[0].numpy() if s>=.2]
        return predict,dict(engine='DocLayout CPU',size=size,threshold=.2,labels=model.names,sha256=sha(path))
    if key!='eynollah':raise ValueError(key)
    from infer import FusedLayout,detect,regions,cv2
    from scales import boxes
    cv2.setNumThreads(3)
    main,line=FusedLayout('main'),FusedLayout('textline')
    def predict(im):
        gray=np.asarray(im)
        m=detect(gray,main,1200,True)[0];l=detect(gray,line,2000)[0]
        mask=regions(m,l)
        result=[]
        factor=np.array(im.size)/np.array(mask.shape[::-1])
        for rid in range(1,int(mask.max())+1):
            contours,_=cv2.findContours((mask==rid).astype('B'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x,y,w,h=cv2.boundingRect(contour)
                result.append(('text',None,np.array([x,y,x+w,y+h])*np.tile(factor,2),np.rint(contour[:,0]*factor).astype(int).tolist()))
        result.extend(('line',None,b[:4],None) for b in boxes(gray,m,l)[0])
        return result
    return predict,dict(engine='MLX E3 FP32',size=[1200,2000],threshold=None,labels=['text','line'])


def kind(label):
    label=label.lower().replace('-','_')
    if label in ('picture','figure','photograph','illustration','map','comics/cartoon','editorial cartoon'):return 'picture'
    if label in ('advertisement','headline'):return label
    if label in ('table','line'):return label
    if label in ('formula','isolate_formula','abandon','checkbox_selected','checkbox_unselected','form'):return 'other'
    if label in ('caption','footnote','list_item','page_footer','page_header','section_header','title','text','plain text','figure_caption','table_caption','formula_caption','table_footnote','code','document_index','key_value_region'):return 'text'
    raise ValueError(label)


def window(predict,im,rect):
    x,y,r,b=rect
    assert 0<=x<r<=im.width and 0<=y<b<=im.height
    tile=im if tuple(rect)==(0,0,*im.size) else im.crop(rect)
    start=perf_counter();raw=predict(tile);elapsed=perf_counter()-start
    detections=[]
    for label,score,box,polygon in raw:
        assert score is None or 0<=score<=1
        left,top,right,bot=np.clip(np.rint(box),0,[r-x,b-y]*2).astype(int).tolist()
        if right<=left or bot<=top:continue
        obj=dict(label=label,kind=kind(label),score=score,box=[x+left,y+top,x+right,y+bot])
        if polygon is not None:obj['polygon']=[[x+u,y+v] for u,v in polygon]
        detections.append(obj)
    return dict(rect=rect,seconds=elapsed,detections=detections)


def bench(key):
    refs,dev=check_assets();assert sha(REF)==(ROOT/'reference.sha256').read_text().strip()
    start=perf_counter();predict,metadata=load(key)
    record=dict(model=key,config=metadata,load_seconds=perf_counter()-start,reference_sha256=sha(REF),pages={})
    for page in refs:
        with Image.open(ROOT/f'{page}-levels.png') as src:
            im=src.convert('L')
        rect=[0,0,*im.size]
        if not record['pages']:
            record['cold_seconds']=window(predict,im,rect)['seconds']
            w,h=im.size
            record['offset_test']=window(predict,im,[round(.3*w),round(.3*h),w,h])
        runs=[window(predict,im,rect) for _ in range(3)]
        boxes=[[(d['label'],d['box']) for d in run['detections']] for run in runs]
        result=runs[0];result.update(times=[run['seconds'] for run in runs],stable=boxes[0]==boxes[1]==boxes[2],source_sha256=dev[page]['sha256'])
        record['pages'][page]=result
        print(key,page,len(boxes[0]),result['stable'],round(np.median(result['times']),3),flush=True)
    record['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (ROOT/f'{key}.json').write_text(json.dumps(record,allow_nan=False))


def environment(key):
    py=sys.executable
    env=dict(os.environ,PYTHONPATH='.',YOLO_CONFIG_DIR=str(ROOT.resolve()/'config'),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',PYTHONDONTWRITEBYTECODE='1')
    if key in ('heron','v8','historic'):
        py=OTHER/'.venv/bin/python3'
        if not py.exists():
            py=OTHER.parents[1]/'.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3'
            env['PYTHONPATH']+=':'+str(OTHER/'.venv/lib/python3.12/site-packages')
    return str(py),env


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        bench(sys.argv[2]);return
    prepare();failed=[]
    for key in sys.argv[1:] or MODELS:
        assert key in MODELS
        py,env=environment(key)
        with (ROOT/f'{key}.log').open('w') as log:
            proc=subprocess.run([str(py),__file__,'--worker',key],env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:failed.append(key)
        print(key,proc.returncode,flush=True)
    if failed:raise SystemExit(f'Failed: {failed}')

if __name__=='__main__':main()
