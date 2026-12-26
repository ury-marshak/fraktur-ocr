"""Stratified native crop review; mark target with red ticks outside ink."""
import hashlib
import json
import sys
from PIL import Image, ImageDraw
from .admission import CORPUS, OUT, pages, save


def select(idx, flags):
    selected = {i:'proposal' for i,s in flags.items() if s['broad'] or s['narrow']}
    pool = [i for i,s in flags.items() if not s['prose'] and i not in selected]
    if pool:
        high = max(pool, key=lambda i:flags[i]['letters'])
        selected[high]='letters'
        pool.remove(high)
        for i in sorted(pool,key=lambda i:hashlib.sha256(f'held:{idx}:{i}'.encode()).digest())[:3]:
            selected[i]='sample'
    return selected


def prepare(split):
    ledger={}
    for idx,meta,path in pages(split):
        result=OUT/f'{idx}.json'
        if not result.exists(): continue
        flags=json.loads(result.read_text())
        selected=select(idx,flags)
        if not selected: continue
        rows={str(r['id']):r for r in json.loads(path.read_text())['lines']}
        im=None
        for i,kind in selected.items():
            key=f'{idx}-{i}'
            r=rows[i]
            ledger[key]=dict(kind=kind,category=meta['category'],ocr=r['text'],box=r['box'],
                             broad=flags[i]['broad'],narrow=flags[i]['narrow'])
            dest=OUT/f'{key}.png'
            if dest.exists(): continue
            if im is None: im=Image.open(CORPUS/meta['file'])
            x,y,a,b=r['box']
            assert (a-x)*(b-y)<.25*im.width*im.height
            pad,side=16,60
            crop=im.crop((x-side,y-pad,a+side,b+pad)).convert('RGB')
            draw=ImageDraw.Draw(crop)
            draw.rectangle((side-2,pad-2,side+a-x+1,pad+b-y+1),outline='red')
            crop.save(dest)
        if im: im.close()
    save(OUT/f'{split}-review.json',ledger)
    print(len(ledger))


if __name__=='__main__': prepare(sys.argv[1])
