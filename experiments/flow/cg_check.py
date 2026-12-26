"""Check whether narrow crops and faint/dark paper explain Bonn failures."""
from .cg_ocr import ROOT, load, gp, normalize, distance, numbers
import json
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
import torch


def process(im, pad, stretch):
    if stretch:
        a=np.asarray(im)
        lo,hi=np.percentile(a,[1,85])
        if hi>lo+20:
            im=Image.fromarray(np.clip((a.astype(float)-lo)*255/(hi-lo),0,255).astype('B'))
    return ImageOps.expand(im,border=(0,round(im.height*pad)),fill=255)


if __name__=='__main__':
    torch.set_num_threads(4)
    model=load()
    rows=json.loads((ROOT/'scores.json').read_text())
    enhanced={l['id']:l['path'] for l in json.load(open('tmp/expC/manifest.json'))[:190]}
    for name,raw,pad,stretch in [('gray15',True,.15,False),('gray30',True,.3,False),('enh20',False,.2,False),('levels15',True,.15,True),('levels',True,0,True)]:
        crops=[process(Image.open(Path('tmp/binphase/raw')/(r['id']+'.png') if raw else enhanced[r['id']]).convert('L'),pad,stretch) for r in rows]
        for r,(txt,_) in zip(rows,gp.recognize(crops,*model),strict=True):
            r[name]=normalize(txt)
            r[name+'_err']=distance(r[name],r['ref'])
        print(name,'edits/exact/numeric/oracle',sum(r[name+'_err'] for r in rows),sum(r[name+'_err']==0 for r in rows),sum(distance(numbers(r['ref']),numbers(r[name])) for r in rows),sum(min(r[name+'_err'],r['gp_err'],r['ey_err']) for r in rows),flush=True)
        (ROOT/'variants.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
