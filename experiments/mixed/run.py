"""Fixed lines, normalized CER and exact ordered digit runs, no training."""
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance
import torch
from experiments.ink.recognize import Eynollah, bonn, eynollah, gp, normalize
from .sample import out, rows

here = Path(__file__).parent
source = (here/'reference.txt').read_bytes()
assert hashlib.sha256(source).hexdigest() == '920db4118246c83d12bec9ff57cfe5370bb80d0241828b7ac6e635a27f7cdf12'
refs = {k:normalize(v) for k,v in (s.split(' ',1) for s in source.decode().splitlines())}
boxes = json.loads((here/'boxes.json').read_text())
assert list(boxes)==list(refs) and len(refs)==125


def crop(k, arm):
    i,n = k.split('.')
    im = Image.open(out/i/f'{n}-{arm}.png').convert('L')
    x,y,r,b = boxes[k]
    assert im.size==(r-x,b-y)
    return im


def predict():
    mx.set_cache_limit(256*1024**2)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    models = {'GP':gp.load(threads=2), 'EY':Eynollah(mx.float32,threads=2)}
    # cg_ocr.load requests eight decoder workers. Limit only this process.
    decoder = gp.rust_module().Decoder
    with patch.object(gp.rust_module(),'Decoder',lambda vocab,_: decoder(vocab,2)):
        models.update(B24=bonn('2024-09-24'), B25=bonn('2025-05-14'))
    results = {}
    for arm, names in [('A1',['GP']),('A0',['EY']),('A2',models),('A3',['GP','EY'])]:
        for name in names:
            model = models[name]
            result = results[name+'-'+arm] = {}
            for j in range(0,len(refs),12):
                ids = list(refs)[j:j+12]
                crops = [crop(k,arm) for k in ids]
                if name=='EY':
                    lines = [(0,None,crop(k,'A1'),np.asarray(c)) for k,c in zip(ids,crops,strict=True)]
                    batch = eynollah(lines,lambda tiles:model.predict(tiles,signals=True))
                else:
                    batch = gp.recognize(crops,*model)
                for k,(txt,_) in zip(ids,batch,strict=True):
                    result[k] = normalize(txt)
            print(name, arm, len(result),flush=True)
    (out/'predictions.json').write_text(json.dumps(results,ensure_ascii=False,indent=1))
    return results


def digits(text):
    return re.findall(r'\d+',text)


def score(results):
    summary = []
    for split in ['development','validation']:
        ids = [k for k in refs if rows[int(k.split('.')[0])-1]['split']==split]
        numbers = [k for k in ids if digits(refs[k])]
        chars = sum(len(refs[k]) for k in ids)
        for arm,pred in results.items():
            assert set(pred)==set(refs)
            err = sum(distance(pred[k],refs[k]) for k in ids)
            exact = sum(pred[k]==refs[k] for k in ids)
            correct = sum(digits(pred[k])==digits(refs[k]) for k in numbers)
            spurious = sum(bool(digits(pred[k])) for k in ids if k not in numbers)
            record = dict(split=split,arm=arm,lines=len(ids),chars=chars,edits=err,
                          cer=round(100*err/chars,3),exact=exact,digit_lines=len(numbers),
                          digit_exact=correct,spurious=spurious)
            print(*record.values())
            summary.append(record)
    (out/'summary.json').write_text(json.dumps(summary,indent=1))
    # Validation only. Full normalized strings, no confidence tuning.
    ey, gp1 = results['EY-A0'], results['GP-A1']
    voted = {k:gp1[k] if gp1[k]==results['B24-A2'][k]==results['B25-A2'][k] else ey[k]
             for k in ids}
    changed = [k for k in ids if voted[k]!=ey[k]]
    diffs = [distance(voted[k],refs[k])-distance(ey[k],refs[k]) for k in changed]
    vote = dict(changed=changed,better=sum(d<0 for d in diffs),worse=sum(d>0 for d in diffs),
                edits=sum(distance(voted[k],refs[k]) for k in ids),chars=chars,
                exact=sum(voted[k]==refs[k] for k in ids),
                digit_exact=sum(digits(voted[k])==digits(refs[k]) for k in numbers))
    digit_changes = [k for k in numbers if digits(ey[k])!=digits(gp1[k]) and
                     digits(gp1[k])==digits(results['B24-A2'][k])==digits(results['B25-A2'][k])]
    vote.update(disputes=sum(gp1[k]!=ey[k] for k in ids),
                digit_disputes=sum(digits(ey[k])!=digits(gp1[k]) for k in numbers),
                digit_only_changes=digit_changes,
                digit_only_exact=sum(digits(gp1[k] if k in digit_changes else ey[k])==digits(refs[k])
                                     for k in numbers))
    print('validation vote',vote)
    (out/'vote.json').write_text(json.dumps(vote,indent=1))


if __name__=='__main__':
    score(predict())
