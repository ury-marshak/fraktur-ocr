"""Run later Bonn checkpoints on the same 190 crops; keep baseline predictions fixed."""
import sys
import json
from pathlib import Path
import torch
from PIL import Image
from .cg_ocr import ROOT,load,gp,normalize,distance,numbers
from .cg_check import process

HASHES={'2024-09-24':'54ad3dc2f49b829673ad07d1905f42a69f90831045ea1243263f6144695bd397', '2025-05-14':'42a8dae49166824f8ca6c695f6589d23e878c74e6005470b853ccaf8ab43aef9'}


def run(date):
    model=load(ROOT/date,HASHES[date])
    rows=json.loads((ROOT/'scores.json').read_text())
    enhanced={l['id']:l['path'] for l in json.load(open('tmp/expC/manifest.json'))[:190]}
    for name in ['levels','cg','cg_raw']:
        crops=[process(Image.open(enhanced[r['id']] if name=='cg' else Path('tmp/binphase/raw')/(r['id']+'.png')).convert('L'),0,name=='levels') for r in rows]
        for r,(txt,_) in zip(rows,gp.recognize(crops,*model),strict=True):
            r[name]=normalize(txt)
            r[name+'_err']=distance(r[name],r['ref'])
        print(date,name,'edits/exact/numeric/oracle',sum(r[name+'_err'] for r in rows),sum(r[name+'_err']==0 for r in rows),sum(distance(numbers(r['ref']),numbers(r[name])) for r in rows),sum(min(r[name+'_err'],r['gp_err'],r['ey_err']) for r in rows),flush=True)
    (ROOT/date/'scores.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))


if __name__=='__main__':
    torch.set_num_threads(4)
    run(sys.argv[1])
