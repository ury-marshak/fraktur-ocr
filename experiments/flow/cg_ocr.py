"""Compare Bonn's released Kraken model on the frozen Experiment C references."""
import hashlib
import json
from pathlib import Path
import re
import torch
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance
from fraktur_ocr.pipeline import german_print, eynollah
from fraktur_ocr.recognition import german_print as gp
from fraktur_ocr.recognition.mlx_eynollah import Eynollah
from fraktur_ocr.review import normalize
import numpy as np
import mlx.core as mx

ROOT = Path('tmp/flow/cg')
SHA = 'a11c029bdf8cdc836a6e59fb209a1da97010b1da17184f121505e555d97cd5f9'


class Native:
    """Kraken torch logits with the same blank-last CTC adapter as German Print."""
    def __init__(self, net):
        self.net = net

    def forward_mlx(self, inputs, lengths):
        logits, sizes = self.net.nn(inputs, lengths)
        return mx.array(logits.squeeze(2).transpose(1,2).contiguous().numpy()), sizes


def load(root=ROOT,sha=SHA):
    path = root/'ocr.mlmodel'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    model = gp.RecognitionTaskModel.load_model(str(path)).eval()
    cfg = model.resolve_config(gp.RecognitionInferenceConfig(num_line_workers=0, accelerator='cpu', device=1, num_threads=4, batch_size=16))
    net = model.net
    assert net.input == (1,1,120,0)
    chars = {v[0]:c for c,v in net.codec.c2l.items() if len(v)==1}
    assert len(chars)==len(net.codec.c2l)==net.nn.O_18.lin.out_features-1
    vocab = [chars[i+1] for i in range(len(chars))]+['']
    return cfg, Native(net.eval()), gp.rust_module().Decoder(vocab,8)


def numbers(text):
    return re.findall(r'\d+(?:[.,]\d+)?|\b[IVXLCDM]+\b|[¼½¾]',text)


def score(rows):
    for kind in ('all','body','cap'):
        group=[r for r in rows if kind=='all' or r['kind']==kind]
        print(kind,len(group),sum(len(r['ref']) for r in group))
        for name in ('gp','ey','cg','cg_raw'):
            print(name, 'edits/exact/num',sum(r[name+'_err'] for r in group),sum(r['ref']==r[name] for r in group),
                  sum(distance(numbers(r['ref']),numbers(r[name])) for r in group))
    print('oracle pair/triple',*[sum(min(r[n+'_err'] for n in names) for r in rows) for names in [('gp','ey'),('gp','ey','cg')]])
    print('cg strictly beats both', [r['id'] for r in rows if r['cg_err']<min(r['gp_err'],r['ey_err'])])
    for base in ['gp','ey']:
        print('two of three, fallback',base,sum(r['cg_err'] if r['cg'] in (r['gp'],r['ey']) else r[base+'_err'] for r in rows))


if __name__=='__main__':
    torch.set_num_threads(4)
    src=Path('tmp/expC')
    refs=json.loads((src/'reference.json').read_text())
    manifest=json.loads((src/'manifest.json').read_text())[:190]
    assert len(manifest)==len(refs)==190 and {l['id'] for l in manifest}==set(refs)
    lines=[]
    rows=[]
    for l in manifest:
        path=Path(l['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==l['sha256']
        enhanced=Image.open(path).convert('L')
        raw=Image.open(Path('tmp/binphase/raw')/(l['id']+'.png')).convert('L')
        assert raw.size==enhanced.size
        lines.append((0,None,enhanced,np.asarray(raw)))
        ref=refs[l['id']]
        rows.append(dict(id=l['id'],kind=ref['kind'],ref=normalize(ref['text'])))
    cg=load()
    for name,items in [('cg',lines),('cg_raw',[(0,None,Image.fromarray(r),r) for _,_,_,r in lines]),('gp',lines),('ey',lines)]:
        if name=='ey':
            model=Eynollah(mx.float32)
            pred=eynollah(items,lambda tiles:model.predict(tiles,signals=True))
        else:
            pred=german_print(items,*(gp.load() if name=='gp' else cg))
        for row,(text,_) in zip(rows,pred,strict=True):
            row[name]=normalize(text)
            row[name+'_err']=distance(row['ref'],row[name])
        print(name,sum(r[name+'_err'] for r in rows),flush=True)
        (ROOT/'scores.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
    score(rows)
