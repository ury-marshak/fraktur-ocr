"""Experiment C: C0 German Print MLX and C1 native Digitue Kraken."""
import hashlib,json,resource,sys,time
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from PIL import Image
from benchmark_lines import BBoxLine,RecognitionTaskModel,config,mx,net,recognize

root=Path('tmp/expC')
manifest=json.loads((root/'manifest.json').read_text())
prior=json.loads((root/'prior.json').read_text())
label=sys.argv[1]
name={'C0':'german_print','C1':'digitue','digitue_mlx':'digitue'}[label]
mx.enable_compile();net._step=mx.compile(net._step)
model=RecognitionTaskModel.load_model(f'models/{name}_best.mlmodel').eval()
if label=='C1':
    # benchmark_dewarp.prepare supplies the same proportional resize to both.
    # Leave the Kraken forward pass and CTC implementation untouched.
    class Native:
        decode=staticmethod(model.net._rec_predict)
    engine=Native();cfg=config(model,'mps',48)
else:
    engine=net.GermanPrint.load(f'models/{name}_fp16.safetensors');cfg=config(model,'cpu',96)
original=model.predict

def process(records):
    items=[];scores=[]
    for row in records:
        path=Path(row['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        im=Image.open(path).convert('L');items.append((BBoxLine(id=row['id'],bbox=(0,0,*im.size)),im))
    def capture(*args,**kwargs):
        for pred in original(*args,**kwargs):
            scores.append(mean(map(float,pred.confidences)) if len(pred.confidences) else 0.)
            yield pred
    start=time.perf_counter()
    with patch.object(model,'predict',capture):texts=recognize(items,model,cfg,engine)
    elapsed=time.perf_counter()-start
    order=sorted(range(len(items)),key=lambda i:items[i][1].width/items[i][1].height)
    conf=dict(zip(order,scores,strict=True))
    return {item[0].id:dict(text=texts[i],confidence=conf[i]) for i,item in enumerate(items)},elapsed

if __name__=='__main__':
    process(manifest[:12]);results={};seconds=0
    for start in [0,*range(190,len(manifest),192)]:
        batch,elapsed=process(manifest[start:190 if not start else start+192]);seconds+=elapsed;results.update(batch)
        metrics=dict(lines=len(results),seconds=seconds,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     prior_changes=sum(r['text']!=prior[k] for k,r in results.items()),blanks=sum(not r['text'] for r in results.values()))
        print(label,metrics,flush=True)
        for suffix,obj in [('',results),('_metrics',metrics)]:
            p=root/f'{label}{suffix}.json';p.with_suffix('.part').write_text(json.dumps(obj,ensure_ascii=False));p.with_suffix('.part').replace(p)
