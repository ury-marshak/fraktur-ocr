"""Apply full-page transforms before using the archived Phase C crop maps."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from .tones import OUT,variants

BASE=Path('tmp/binphase')


def apply(gray,d):
    l,t,r,b=d['box']
    if d['op']=='warp':
        pix=cv2.remap(gray,d['xx'],d['yy'],cv2.INTER_CUBIC,borderValue=255)
        pix[d['mask']==0]=255
    else:
        pix=gray[t:b,l:r].copy()
        pix[d['mask']==0]=255
        pix=cv2.warpAffine(pix,d['matrix'],(r-l,b-t),flags=cv2.INTER_CUBIC,borderValue=255)
        x,y,u,v=d['clip']
        pix=pix[y:v,x:u]
    return pix


def existing(page):
    paths={'1':'tmp/kraken/annoshow-plus-levels.png','2':'tmp/kraken/annoshow-plus (1)-levels.png','6':'tmp/page06/page06-levels.png'}
    return cv2.imread(paths[page] if page in paths else str(next(Path('tmp/heldout').glob(page+'*-levels.png'))),0)


def run(early_only=False):
    rows=json.loads(Path('tmp/expC/manifest.json').read_text())[:190]
    folder=OUT/'refs'
    folder.mkdir(exist_ok=True,parents=True)
    times={}
    for p in sorted(set(r['page'] for r in rows)):
        raw=cv2.imread(str(BASE/'pages'/f'{p}.png'),0)
        enh=existing(p)
        maps={}
        for r in rows:
            if r['page']!=p: continue
            k=r['id']
            with np.load(BASE/'maps'/f'{k}.npz') as d: maps[k]=dict(d)
            assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
            assert np.array_equal(apply(raw,maps[k]),cv2.imread(str(BASE/'raw'/f'{k}.png'),0)),k
            assert np.array_equal(apply(enh,maps[k]),cv2.imread(r['path'],0)),k
        start=perf_counter()
        for arm,image in variants(raw,enh,p in ('1897','1907','1912','1919'),early_only):
            times.setdefault(p,{})[arm]=perf_counter()-start
            if arm.startswith('A'):
                dest=folder/arm
                dest.mkdir(exist_ok=True)
                for k,d in maps.items():
                    assert cv2.imwrite(str(dest/f'{k}.png'),apply(image,d))
            start=perf_counter()
        print(p,len(maps),round(sum(times[p].values()),2),flush=True)
        (OUT/('early-timing.json' if early_only else 'timing.json')).write_text(json.dumps(times,indent=1))


if __name__=='__main__': run()
