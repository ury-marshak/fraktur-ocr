"""Same spatial inputs, frozen Eynollah split points and Rust beam width 10."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
import torch
import mlx.core as mx
from fraktur_ocr.pipeline import eynollah
from fraktur_ocr.recognition.mlx_eynollah import Eynollah
from fraktur_ocr.recognition import german_print as gp
from fraktur_ocr.review import normalize
from experiments.flow.cg_release import load,ROOT,HASHES
from experiments.flow.cg_check import process
from .tones import OUT,NAMES


def bonn(date):
    cfg,native,decoder=load(ROOT/date,HASHES[date])
    # Only the pinned checkpoints, validated by cg_ocr.load. The production
    # loader deliberately accepts only Mannheim/Digitue codec sizes.
    def vocab(codec,classes):
        chars={v[0]:c for c,v in codec.items() if len(v)==1}
        assert set(chars)==set(range(1,classes)) and len(codec)==len(chars)
        return chars
    with patch.object(gp.net,'vocabulary',vocab):
        net=gp.net.GermanPrint(native.net,'float32')
    return cfg,net,decoder


def run(dataset):
    root=OUT/dataset
    if dataset=='refs':
        ids=[r['id'] for r in json.loads(Path('tmp/expC/manifest.json').read_text())[:190]]
    else:
        ids=list(json.loads((root/'targets.json').read_text()))
        assert len(ids)==61
    mx.set_cache_limit(512*1024**2)
    torch.set_num_threads(4)
    models={'GP':gp.load(), 'EY':Eynollah(mx.float32), 'B24':bonn('2024-09-24'),'B25':bonn('2025-05-14')}
    anchors={k:Image.open(root/'A1'/f'{k}.png').convert('L') for k in ids}
    for arm in ['A0','A1','A3','A7','A2','A12','A13','A14','A15','A4','A5','A6','A8','A9','A10','A11','B0','A16','A17','A18']:
        if (root/(arm+'.json')).exists():continue
        keys=ids if arm!='A16' else [k for k in ids if (root/arm/f'{k}.png').exists()]
        if not keys:continue
        crops=[Image.open(root/('A0' if arm=='B0' else arm)/f'{k}.png').convert('L') for k in keys]
        if arm=='B0':crops=[process(c,0,True) for c in crops]
        readings={k:{} for k in keys}
        start=perf_counter()
        for name,model in models.items():
            if name=='EY':
                lines=[(0,None,anchors[k],np.asarray(c)) for k,c in zip(keys,crops,strict=True)]
                outputs=eynollah(lines,lambda tiles:model.predict(tiles,signals=True))
            else:
                outputs=gp.recognize(crops,*model)
            for k,(text,_) in zip(keys,outputs,strict=True):readings[k][name]=normalize(text)
        (root/(arm+'.json')).write_text(json.dumps(readings,ensure_ascii=False))
        print(dataset,arm,len(keys),round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=['refs','stress'])
    run(parser.parse_args().dataset)
