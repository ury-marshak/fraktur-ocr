"""Run from the project root: (source kraken-env.sh && python3 benchmark_mlx.py).

Requires Kraken 7.3, mlx 0.33.0, models/german_print_best.mlmodel and the
ANNO JPEGs. Uses CPU Kraken extraction/decoding for the MLX path. Reference
is a live PyTorch MPS run with exactly the same sorted batches.
"""
import argparse
import csv
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import torch
from PIL import Image
from compare_kraken import normalize, distance
from enhance import enhance
from kraken_pages import (PAGES, root, layout, deskew, Segmentation,
                          RecognitionTaskModel, RecognitionInferenceConfig)
from mlx_german_print import GermanPrint


def load_pages():
    for stem, zones in PAGES.items():
        path = root/(stem+'-levels.png')
        if not path.exists():
            path = enhance(Path(stem+'.jpeg'), root)
        im = deskew(Image.open(path).convert('L'), .021 if stem.endswith('(1)') else 0)
        lines = list(layout(im, zones))
        def ratio(i):
            x, y, r, b = lines[i].bbox
            return (r-x)/(b-y)
        order = sorted(range(len(lines)), key=ratio)
        seg = Segmentation(type='bbox', imagename=str(path), text_direction='horizontal-lr',
                           script_detection=False, lines=[lines[i] for i in order])
        yield im, seg, order


def config(model, device, batch):
    return model.resolve_config(RecognitionInferenceConfig(num_line_workers=0, accelerator=device,
                                device=1, num_threads=3, batch_size=batch))


def verify(model, engine, pages):
    # Compare real line inputs before softmax/CTC, including mixed lengths.
    net = model.net.nn
    original = net.forward
    stats = []
    def compare(x, lengths):
        ref, sizes = original(x, lengths)
        actual, outs = engine(x, lengths)
        assert torch.equal(sizes, outs)
        err = (actual-ref).abs()
        stats.append(dict(batch=len(x), max=err.max().item(), mean=err.mean().item()))
        torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.0001)
        return actual, outs
    with patch.object(net, 'forward', compare):
        for im, seg, _ in pages:
            sample = [seg.lines[i] for i in (0, len(seg.lines)//2, -1)]
            for batch in (1, 3):
                list(model.predict(im=im, segmentation=replace(seg, lines=sample), config=config(model,'cpu',batch)))
    assert len(stats)==8
    print('FP32 maximum logit deviation:',max(s['max'] for s in stats),flush=True)
    return stats


def recognize(model, engine, cfg, page):
    im, seg, order = page
    with patch.object(model.net.nn,'forward',engine) if engine else nullcontext():
        start = perf_counter()
        preds = list(model.predict(im=im,segmentation=seg,config=cfg))
        text = [None]*len(order)
        for i,pred in zip(order,preds,strict=True):
            text[i] = pred.prediction
        if engine:
            mx.synchronize()
        else:
            torch.mps.synchronize()
        elapsed = perf_counter()-start
    return text,round(elapsed,4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=int,default=96)
    parser.add_argument('--runs',type=int,default=3)
    parser.add_argument('--fp16',action='store_true',help='also test half precision after FP32')
    args = parser.parse_args()
    if min(args.batch,args.runs)<1:
        parser.error('batch and runs must be positive')
    torch.set_num_threads(3)
    mx.set_default_device(mx.gpu)
    mx.disable_compile()  # use packaged Metal kernels, no system compiler cache required
    out = root/'mlx'/f'b{args.batch}'
    out.mkdir(parents=True,exist_ok=True)
    pages = list(load_pages())
    refs = {(int(p),int(i)):normalize(t) for p,i,t in csv.reader(Path('kraken-reference.tsv').read_text().splitlines(),delimiter='\t')}
    weights = 'models/german_print_best.mlmodel'
    cpu = RecognitionTaskModel.load_model(weights).eval()
    mps = RecognitionTaskModel.load_model(weights).eval()
    fp32 = GermanPrint(cpu.net)
    results = {'logits':verify(cpu,fp32,pages),'runs':[]}
    baseline = {}
    for name in ['mps','mlx32']+(['mlx16'] if args.fp16 else []):
        model = mps if name=='mps' else cpu
        engine = None if name=='mps' else fp32 if name=='mlx32' else GermanPrint(cpu.net,'float16')
        cfg = config(model,'cpu' if engine else 'mps',args.batch)
        for p,page in enumerate(pages,1):
            times = []
            for trial in range(args.runs):
                text,elapsed = recognize(model,engine,cfg,page)
                times.append(elapsed)
                if trial==0:
                    first = text
                if first != text or not all(t.strip() for t in text):
                    raise RuntimeError(f'{name} page {p}: inconsistent or empty transcription')
            if name=='mps':
                baseline[p] = text
            changed = [i for i,(a,b) in enumerate(zip(text,baseline[p],strict=True)) if a!=b]
            errors = sum(distance(ref,normalize(text[i])) for (n,i),ref in refs.items() if p==n)
            record = dict(engine=name,page=p,lines=len(text),seconds=times,median=median(times),
                          edits=errors,changed_indices=changed)
            (out/f'{name}-{p}.txt').write_text('\n'.join(text)+'\n')
            results['runs'].append(record)
            (out/'results.json').write_text(json.dumps(results,indent=2))
            print(name,p,times,errors,'edits',len(changed),'changed',flush=True)
        if name=='mlx32' and any(r['changed_indices'] for r in results['runs']):
            raise RuntimeError('FP32 transcription mismatch; inspect output before testing FP16')


if __name__=='__main__':
    main()
