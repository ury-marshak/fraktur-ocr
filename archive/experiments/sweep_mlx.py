"""Run export_mlx.py first. Test disk-loaded MLX weights against MPS batch 96."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import mlx.core as mx
import torch
from benchmark_mlx import config, load_pages, recognize, verify
from compare_kraken import normalize, distance
from kraken_pages import root, RecognitionTaskModel
import mlx_german_print
from mlx_german_print import GermanPrint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true', help='Compile the recurrent step with MLX')
    parser.add_argument('--batches', type=int, nargs='+', default=[96,128,144,192,256])
    args = parser.parse_args()
    if min(args.batches) < 1:
        parser.error('Batch sizes must be positive')
    torch.set_num_threads(3)
    mx.set_default_device(mx.gpu)
    if args.compile:
        mx.enable_compile()
        mlx_german_print._step = mx.compile(mlx_german_print._step)
    else:
        mx.disable_compile()
    out = root/'mlx'/('sweep-compiled' if args.compile else 'sweep')
    out.mkdir(parents=True, exist_ok=True)
    pages = list(load_pages())
    refs = {(int(p),int(i)):normalize(t) for p,i,t in csv.reader(Path('kraken-reference.tsv').read_text().splitlines(),delimiter='\t')}
    # Keep Kraken's original extractor and decoder. Only the reference and
    # numerical checks execute the PyTorch network.
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engines = {bits:GermanPrint.load(f'models/german_print_fp{bits}.safetensors') for bits in (32,16)}
    results = {'logits':verify(model,engines[32],pages), 'runs':[]}
    baseline = []
    for i,page in enumerate(pages,1):
        text,_ = recognize(model,None,config(model,'mps',96),page)
        assert all(t.strip() for t in text)
        baseline.append(text)
        (out/f'mps96-{i}.txt').write_text('\n'.join(text)+'\n')
    for batch in args.batches:
        for bits,engine in engines.items():
            cfg = config(model,'cpu',batch)
            for p,page in enumerate(pages,1):
                times = []
                for trial in range(3):
                    text,elapsed = recognize(model,engine,cfg,page)
                    times.append(elapsed)
                    if trial==0:
                        first = text
                    assert text==first, (batch,bits,p,'unstable')
                blank = [i for i,t in enumerate(text) if not t.strip()]
                changed = [i for i,(a,b) in enumerate(zip(text,baseline[p-1],strict=True)) if a!=b]
                edits = sum(distance(ref,normalize(text[i])) for (n,i),ref in refs.items() if p==n)
                results['runs'].append(dict(batch=batch,bits=bits,page=p,seconds=times,median=median(times),
                                            edits=edits,blank=blank,changed=changed))
                (out/f'b{batch}-fp{bits}-{p}.txt').write_text('\n'.join(text)+'\n')
                (out/'results.json').write_text(json.dumps(results,indent=2))
                print(batch,bits,p,times,edits,'edits',len(blank),'blank',len(changed),'changed',flush=True)


if __name__=='__main__':
    main()
