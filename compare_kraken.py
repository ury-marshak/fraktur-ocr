"""Paired recognition benchmark. Run after sourcing kraken-env.sh."""
import csv
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter
from PIL import Image
import torch
from kraken_pages import (PAGES, root, layout, deskew, Segmentation,
                          RecognitionTaskModel, RecognitionInferenceConfig)


def normalize(s):
    return re.sub(r'(?<=\d) +(?=[½¼¾])', '', ' '.join(s.replace('ſ','s').split()))


def distance(a,b):
    prev = list(range(len(b)+1))
    for i,c in enumerate(a,1):
        row = [i]
        for j,d in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(c!=d)))
        prev = row
    return prev[-1]


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


if __name__ == '__main__':
    out = root/'comparison'
    out.mkdir(exist_ok=True)
    refs = {(int(p),int(n)):normalize(t) for p,n,t in csv.reader(Path('kraken-reference.tsv').read_text().splitlines(),delimiter='\t')}
    summary = []
    print('MPS available:',torch.backends.mps.is_available())
    for page,(stem,zones) in enumerate(PAGES.items(),1):
        images = {'original':Image.open(stem+'.jpeg').convert('L'),
                  'levels':Image.open(root/(stem+'-levels.png')).convert('L')}
        for im in images.values():
            deskew(im, .021 if page==2 else 0)
        lines = list(layout(images['levels'],zones))
        seg = Segmentation(type='bbox',imagename=stem+'.jpeg',text_direction='horizontal-lr',script_detection=False,lines=lines)
        predictions = {}
        for name in ('german_print','digitue'):
            model = RecognitionTaskModel.load_model(f'models/{name}_best.mlmodel')
            cfg = model.resolve_config(RecognitionInferenceConfig(num_line_workers=0))
            observed = set()
            conv = next(m for m in model.modules() if isinstance(m,torch.nn.Conv2d))
            hook = conv.register_forward_pre_hook(lambda m,args: observed.add(args[0].device.type))
            from dataclasses import replace
            list(model.predict(im=images['levels'],segmentation=replace(seg,lines=lines[:3]),config=cfg))
            hook.remove()
            device, = observed
            print(name,device,'weights',conv.weight.device,flush=True)
            times = {v:[] for v in images}
            for trial in range(3):
                for variant in list(images)[::(-1 if (trial+page+(name=='digitue'))%2 else 1)]:
                    sync(device)
                    start = perf_counter()
                    preds = list(model.predict(im=images[variant],segmentation=seg,config=cfg))
                    sync(device)
                    times[variant].append(round(perf_counter()-start,4))
                    assert len(lines)==len(preds) and conv.weight.device.type==device
                    text = [p.prediction for p in preds]
                    assert predictions.setdefault((name,variant),text)==text
            for variant,ts in times.items():
                text = predictions[name,variant]
                (out/f'{page}-{name}-{variant}.txt').write_text('\n'.join(text)+'\n')
                sample = [(ref,normalize(text[n])) for (p,n),ref in refs.items() if p==page]
                edits = sum(distance(a,b) for a,b in sample)
                chars = sum(len(a) for a,b in sample)
                record = dict(page=page,model=name,input=variant,device=device,seconds=ts,median=median(ts),lines=len(lines),edits=edits,chars=chars,cer=round(100*edits/chars,3),exact=sum(a==b for a,b in sample))
                print(record,flush=True)
                summary.append(record)
                (out/'results.json').write_text(json.dumps(summary,indent=2))
        with (out/f'{page}-comparison.tsv').open('w') as f:
            w=csv.writer(f,delimiter='\t')
            w.writerow(['index','id','reference',*['-'.join(k) for k in predictions]])
            for n,line in enumerate(lines):
                w.writerow([n,line.id,refs.get((page,n),''),*[t[n] for t in predictions.values()]])
