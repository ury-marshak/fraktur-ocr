"""Compare compiled MLX FP16 with Kraken vs native decoding on both ANNO scans.
Run after export_mlx.py: (source kraken-env.sh && python3 profile_mlx.py).
"""
import json
from collections import Counter
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
from kraken.models import ctc
import mlx_german_print as network
from benchmark_mlx import load_pages, config
from kraken_pages import RecognitionTaskModel, root


class Stages:
    """Synchronize at stage boundaries only in the separate profiling pass."""
    def __init__(self):
        self.times = Counter()
        self.last = perf_counter()

    def __call__(self, name, *arrays):
        if arrays:
            mx.eval(*arrays)
        now = perf_counter()
        self.times[name] += now-self.last
        self.last = now


def run(model, engine, cfg, page, native, profile=False):
    im, seg, order = page
    net = model.net
    if cfg.return_logits or cfg.temperature != 1:
        raise ValueError('Native decoder requires temperature 1 and return_logits=False')
    old_decode = net._rec_predict
    old_boxes = net._recognize_box_lines
    mark = Stages() if profile else None

    class TimedTransforms(ctc.ImageInputTransforms):
        def __call__(self, image):
            mark('Extraction + setup + checks')
            for transform in self.transforms:
                image = transform(image)
                fn = getattr(transform, 'func', transform)
                name = getattr(fn, '__name__', type(fn).__name__)
                mark('Transform: '+name)
            return image

    def boxes(*args, **kwargs):
        mark('Extraction + setup + checks')
        yield from old_boxes(*args, **kwargs)
        mark('Boxes + bidi + result emission')

    def decode(inputs, lengths):
        mark('Batch padding + stack')
        if native:
            return engine.decode(inputs, lengths, mark)
        result = old_decode(inputs, lengths)
        mark('PyTorch softmax + Kraken CTC')
        return result

    def forward(inputs, lengths):
        return engine(inputs, lengths, mark)

    # The timed path uses no per-stage synchronization or timing callbacks.
    with patch.object(net, '_recognize_box_lines', boxes if profile else old_boxes), \
         patch.object(ctc, 'ImageInputTransforms', TimedTransforms if profile else ctc.ImageInputTransforms), \
         patch.object(net, '_rec_predict', decode if profile else engine.decode if native else old_decode), \
         patch.object(net.nn, 'forward', forward if profile else engine):
        start = perf_counter()
        if mark:
            mark.last = start
        records = [None]*len(order)
        for i, rec in zip(order, model.predict(im=im, segmentation=seg, config=cfg), strict=True):
            records[i] = rec
        mx.synchronize()
        elapsed = perf_counter()-start
        if mark:
            mark('Finish')
    return records, elapsed, dict(mark.times) if mark else {}


def check(expected, actual):
    diffs = []
    for i,(a,b) in enumerate(zip(expected,actual,strict=True)):
        if not b.prediction.strip() or a.prediction != b.prediction:
            raise AssertionError((i,a.prediction,b.prediction))
        if not np.array_equal(a.cuts,b.cuts):
            raise AssertionError(f'Position mismatch on line {i}')
        assert len(a.confidences)==len(b.confidences)==len(a.prediction)
        diffs.extend(abs(x-y) for x,y in zip(a.confidences,b.confidences))
    assert max(diffs) < 1e-5, max(diffs)
    return dict(chars=len(diffs),max_abs=max(diffs),mean_abs=float(np.mean(diffs)))


def main():
    mx.set_default_device(mx.gpu)
    mx.enable_compile()
    network._step = mx.compile(network._step)
    torch.set_num_threads(3)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engine = network.GermanPrint.load('models/german_print_fp16.safetensors')
    cfg = config(model,'cpu',96)
    out = root/'mlx'/'decode'
    out.mkdir(parents=True,exist_ok=True)
    report = []
    for p,page in enumerate(load_pages(),1):
        mode = ('kraken','native')
        times = {key:[] for key in mode}
        stages = {key:[] for key in mode}
        checks = []
        for trial in range(8):  # warmup, four alternating timed pairs, three profiled pairs
            for key in mode[::1 if trial%2==0 else -1]:
                records, elapsed, breakdown = run(model,engine,cfg,page,key=='native',trial>=5)
                if trial==0 and key=='kraken':
                    reference = records
                result = check(reference,records)
                if key=='native':
                    checks.append(result)
                if 0<trial<5:
                    times[key].append(elapsed)
                if breakdown:
                    stages[key].append(breakdown)
                if trial==0:
                    (out/f'{key}-{p}.txt').write_text(''.join(r.prediction+'\n' for r in records))
        report.append(dict(page=p,lines=len(reference),seconds=times,stages=stages,checks=checks))
        (out/'results.json').write_text(json.dumps(report,indent=2))
        print(p,{k:median(v) for k,v in times.items()},checks[0],flush=True)
    for key in mode:
        total = Counter()
        for page in report:
            samples = page['stages'][key]
            total.update({k:median(s[k] for s in samples) for k in samples[0]})
        print(key,'stage medians in ms:',{k:round(v*1000,1) for k,v in total.items()})


if __name__=='__main__':
    main()
