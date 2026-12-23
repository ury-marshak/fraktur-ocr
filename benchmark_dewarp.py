"""Compare Kraken, proportional Lanczos resize and batched Metal normalization.
Run after export_mlx.py: (source kraken-env.sh && python3 benchmark_dewarp.py).
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
from PIL import Image
from kraken.models import ctc
from kraken.lib.lineest import CenterNormalizer, dewarp
from benchmark_mlx import config, load_pages
from compare_kraken import normalize, distance
from kraken_pages import RecognitionTaskModel, root
import mlx_german_print as network
import mlx_dewarp


def prepare(method, crops):
    if method == 'kraken':
        normalizer = CenterNormalizer(120)
        return [dewarp(normalizer, im).convert('L') for im in crops]
    if method == 'resize':
        return [im.resize((int(im.width*120/im.height),120),Image.Resampling.LANCZOS) for im in crops]
    return mlx_dewarp.dewarp(crops)


def run(method, page, model, cfg, engine, *, allow_blank=False):
    im, seg, order = page
    start = perf_counter()
    crops = [ctc._extract_line(task)[0] for task in ctc._prepare_line_tasks(im,seg)]
    assert all(crop.mode=='L' for crop in crops)
    t0 = perf_counter()
    prepared = prepare(method,crops)
    t1 = perf_counter()
    # Retain the original crops for Kraken's coordinate scaling. With zero
    # workers they arrive in order. Replace only the grayscale/dewarp prefix.
    pending = iter(zip(crops,prepared,strict=True))
    class Prepared(ctc.ImageInputTransforms):
        def __call__(self, crop):
            original,line = next(pending)
            assert original is crop
            for op in self.transforms[3:]:
                line = op(line)
            return line

    def tasks(*args):
        return ((crop,i) for i,crop in enumerate(crops))

    text = [None]*len(order)
    with patch.object(ctc,'_prepare_line_tasks',tasks), patch.object(ctc,'_extract_line',lambda pair:pair), \
         patch.object(ctc,'ImageInputTransforms',Prepared), patch.object(model.net,'_rec_predict',engine.decode):
        for i,pred in zip(order,model.predict(im=im,segmentation=seg,config=cfg),strict=True):
            text[i] = pred.prediction
    mx.synchronize()
    end = perf_counter()
    assert next(pending,None) is None and all(t is not None for t in text)
    assert allow_blank or all(t.strip() for t in text)
    return text, prepared, dict(normalization=t1-t0,total=end-start,recognition=end-t1)


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['german_print', 'digitue'], default='german_print')
    name = parser.parse_args().model
    return name, root/('dewarp' if name=='german_print' else 'dewarp-digitue')


def main():
    name, out = options()
    mx.set_default_device(mx.gpu)
    mx.enable_compile()
    network._step = mx.compile(network._step)
    torch.set_num_threads(3)
    engine = network.GermanPrint.load(f'models/{name}_fp16.safetensors')
    model = RecognitionTaskModel.load_model(f'models/{name}_best.mlmodel').eval()
    assert engine.chars == network.vocabulary(model.net.codec.c2l, model.net.nn.O_18.lin.out_features)
    cfg = config(model,'cpu',96)
    refs = {(int(p),int(i)):normalize(t) for p,i,t in csv.reader(Path('kraken-reference.tsv').read_text().splitlines(),delimiter='\t')}
    if name == 'digitue':
        from benchmark_mlx import verify
        verify(model, network.GermanPrint.load('models/digitue_fp32.safetensors'), load_pages())
    out.mkdir(parents=True,exist_ok=True)
    methods = ['kraken','resize','mlx']
    report = []
    for p,page in enumerate(load_pages(),1):
        times = {m:[] for m in methods}
        samples = {}
        # One warmup, then rotate execution order over three timed trials.
        for trial in range(4):
            for m in methods[trial:]+methods[:trial]:
                text,images,timing = run(m,page,model,cfg,engine)
                if trial==0:
                    samples[m] = text,images
                else:
                    assert samples[m][0]==text, (p,m,'unstable text')
                    times[m].append(timing)
                print(p,trial,m,round(timing['normalization'],4),round(timing['total'],3),flush=True)
        base,originals = samples['kraken']
        archived = root/'mlx'/'decode'/f'kraken-{p}.txt'
        if name == 'digitue':
            from benchmark_mlx import recognize
            reference, _ = recognize(model, model.net.nn.forward, cfg, page)
            print('Kraken vs MLX FP16 differences:', sum(a!=b for a,b in zip(reference,base,strict=True)))
            (out/f'kraken-cpu-{p}.txt').write_text('\n'.join(reference)+'\n')
        elif archived.exists():
            assert archived.read_text()=='\n'.join(base)+'\n'
        with (out/f'page-{p}.tsv').open('w') as f:
            writer = csv.writer(f,delimiter='\t')
            writer.writerow(['index','reference',*methods])
            for i,values in enumerate(zip(*(samples[m][0] for m in methods),strict=True)):
                writer.writerow([i,refs.get((p,i),''),*values])
        for m,(text,images) in samples.items():
            same = [(a,b) for a,b in zip(originals,images) if a.size==b.size]
            mae = [float(np.abs(np.asarray(a,dtype=float)-np.asarray(b)).mean()) for a,b in same]
            errors = sum(distance(ref,normalize(text[i])) for (n,i),ref in refs.items() if n==p)
            record = dict(model=name,page=p,method=m,lines=len(text),edits=errors,
                          changed=sum(a!=b for a,b in zip(text,base)),same_width=len(same),
                          mean_line_mae=float(np.mean(mae)) if mae else None,
                          median={k:median(t[k] for t in times[m]) for k in times[m][0]},seconds=times[m])
            print({k:v for k,v in record.items() if k!='seconds'},flush=True)
            report.append(record)
        (out/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
