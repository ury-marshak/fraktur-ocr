"""Run with (source kraken-env.sh && python3 benchmark_kraken.py)."""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from PIL import Image
from compare_kraken import normalize, distance, sync
from kraken_pages import (PAGES, root, layout, deskew, Segmentation,
                          RecognitionTaskModel, RecognitionInferenceConfig)

out = root/'performance'
out.mkdir(exist_ok=True)
refs = {(int(p),int(n)):normalize(t) for p,n,t in csv.reader(Path('kraken-reference.tsv').read_text().splitlines(),delimiter='\t')}
pages = []
for page,(stem,zones) in enumerate(PAGES.items(),1):
    path = root/(stem+'-levels.png')
    im = deskew(Image.open(path).convert('L'), .021 if page==2 else 0)
    lines = list(layout(im,zones))
    seg = Segmentation(type='bbox',imagename=str(path),text_direction='horizontal-lr',script_detection=False,lines=lines)
    baseline = (root/'comparison'/f'{page}-german_print-levels.txt').read_text().rstrip('\n').split('\n')
    assert len(lines)==len(baseline)
    pages.append((im,seg,baseline))


def run(device,threads,batch,order='reading'):
    label = f'{device}-t{threads}-b{batch}'
    if order != 'reading':
        label += f'-{order}'
    assert order in ('reading','width','control')
    torch.set_num_threads(threads)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel')
    cfg = model.resolve_config(RecognitionInferenceConfig(num_line_workers=0,accelerator=device,
                               device=1,num_threads=threads,batch_size=batch))
    im,seg,_ = pages[0]
    observed = set()
    conv = next(m for m in model.modules() if isinstance(m,torch.nn.Conv2d))
    def check(m,args):
        observed.add((args[0].device.type,args[0].shape[0],torch.get_num_threads()))
    hook = conv.register_forward_pre_hook(check)
    list(model.predict(im=im,segmentation=replace(seg,lines=seg.lines[:max(3,batch)]),config=cfg))
    hook.remove()
    assert (device,min(batch,len(seg.lines)),threads) in observed, observed
    results = []
    for p,(im,seg,baseline) in enumerate(pages,1):
        # Aspect ratio estimates the width after Kraken normalizes line height.
        def width(i):
            x,y,r,b = seg.lines[i].bbox
            return (r-x)/(b-y)
        indices = list(range(len(seg.lines)))
        if order=='width':
            indices.sort(key=width)
        ordered = replace(seg,lines=[seg.lines[i] for i in indices])
        times = []
        checks = []
        for trial in range(3):
            sync(device)
            start = perf_counter()
            preds = list(model.predict(im=im,segmentation=ordered,config=cfg))
            text = [None]*len(indices)
            for i,pred in zip(indices,preds,strict=True):
                text[i] = pred.prediction
            sync(device)
            times.append(round(perf_counter()-start,4))
            assert len(preds)==len(baseline) and conv.weight.device.type==device
            if trial==0:
                first = text
            errors = sum(distance(ref,normalize(text[n])) for (page,n),ref in refs.items() if page==p)
            blank = [line.id for line,t in zip(seg.lines,text) if not t.strip()]
            drift = sum(x!=y for x,y in zip(first,text))
            checks.append(dict(blank=blank,drift=drift,edits=errors))
            if blank or drift:
                print(label,p,trial,'blanks',len(blank),'drift',drift,flush=True)
                (out/f'{label}-{p}-trial{trial}.txt').write_text('\n'.join(text)+'\n')
        sample = [(ref,normalize(text[n])) for (page,n),ref in refs.items() if page==p]
        changed = [line.id for line,a,b in zip(seg.lines,text,baseline) if a!=b]
        (out/f'{label}-{p}.txt').write_text('\n'.join(text)+'\n')
        record = dict(page=p,device=device,threads=threads,batch=batch,seconds=times,median=median(times),
                      order=order,checks=checks,edits=errors,chars=sum(len(a) for a,b in sample),changed_lines=changed)
        results.append(record)
        print(label,p,times,errors,'edits',len(changed),'changed',flush=True)
        (out/f'{label}.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    configs = [('cpu',t,1) for t in (1,2,4,8,10)]+[('mps',3,b) for b in (1,4,8,16,32)]
    if sys.argv[1:]:
        configs = [(d,int(t),int(b),*order) for d,t,b,*order in (s.split(':') for s in sys.argv[1:])]
    for config in configs:
        run(*config)
        if config[0]=='mps':
            torch.mps.empty_cache()
