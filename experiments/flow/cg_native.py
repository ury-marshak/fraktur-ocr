"""Control: reference Kraken baseline transform and greedy CTC on fixed lines."""
import json
from pathlib import Path
import torch
from PIL import Image
from .cg_ocr import ROOT,load,normalize,distance,numbers,gp
from .cg_check import process


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    cfg,engine,_=load()
    net=engine.net
    ops=gp.ImageInputTransforms(1,120,0,1,(cfg.padding,0),False)
    rows=json.loads((ROOT/'scores.json').read_text())
    for name,stretch in [('native_raw',False),('native_levels',True)]:
        chars={v[0]:k for k,v in net.codec.c2l.items()}
        for r in rows:
            crop=Image.open(Path('tmp/binphase/raw')/(r['id']+'.png')).convert('L')
            x=ops(process(crop,0,stretch))[None]
            logits,_=net.nn(x,torch.LongTensor([x.shape[-1]]))
            labels=logits[0,:,0].argmax(0).unique_consecutive().tolist()
            r[name]=normalize(''.join(chars[i] for i in labels if i))
            r[name+'_err']=distance(r[name],r['ref'])
        print(name,sum(r[name+'_err'] for r in rows),sum(r[name+'_err']==0 for r in rows),sum(distance(numbers(r['ref']),numbers(r[name])) for r in rows),flush=True)
        (ROOT/'native.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))


if __name__=='__main__':
    run()
