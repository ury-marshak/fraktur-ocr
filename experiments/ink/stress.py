"""Fixed Phase L component masks, deskew and trim; never reselect a hard line."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from PIL import Image
from fraktur_ocr.enhance import enhance
from fraktur_ocr.layout.crops import crop
from .tones import OUT, variants

PAGES=('10','09','02','21','19','20')


def run(early_only=False):
    dest=OUT/'stress'
    dest.mkdir(exist_ok=True,parents=True)
    targets={}
    for n in ('10','09','02','21','01','03','13','17','23','19','20'):
        folder=Path('tmp/phase-l')/('page'+n)
        page=json.loads((folder/'trace.json').read_text())
        sample=json.loads((Path('tmp/phase-m')/folder.name/'reading.json').read_text())
        source=Path(page['source'])
        assert sample['sha256']==page['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
        with Image.open(source) as im: raw=np.asarray(im.convert('L'))
        with TemporaryDirectory(dir='tmp') as work:
            gray=cv2.imread(str(enhance(source,Path(work))),0)
        tasks=[]
        for j,v in enumerate(page['views']):
            lines=[r for r in sample['rows'].values() if 'context_vote' in r and r['status'] in ('amended','confirmed') and page['lines'][r['id']]['view']==j]
            if not lines: continue
            with np.load(folder/f'view{j}.npz') as data:
                _,cc,stats,_=cv2.connectedComponentsWithStats(data['lines'])
                assert np.array_equal(cc,data['cc'])
            x,u=v['left'],v['right']
            for r in lines:
                line=page['lines'][r['id']]
                key=n+'_'+str(r['id'])
                targets[key]=r['text']
                tasks.append((key,x,u,cc,stats,line))
        for arm,image in variants(raw,gray,early_only=early_only):
            if not arm.startswith('A'): continue
            if n in PAGES and arm in ('A1','A3','A7','A12','A13'):
                assert cv2.imwrite(str(OUT/f'{n}-{arm}.png'),image,[cv2.IMWRITE_PNG_COMPRESSION,1])
            (dest/arm).mkdir(exist_ok=True)
            for key,x,u,cc,stats,line in tasks:
                (a,b,c,d),_,out=crop(gray[:,x:u],cc,stats,line['components'],original=image[:,x:u])
                assert [x+a,b,x+c,d]==line['box']
                assert cv2.imwrite(str(dest/arm/(key+'.png')),out)
        print(n,len(tasks),flush=True)
        (dest/'targets.json').write_text(json.dumps(targets,ensure_ascii=False))
        del tasks,gray,raw,image
    assert len(targets)==61


if __name__=='__main__': run()
