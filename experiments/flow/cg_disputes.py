"""Evaluate exact digit sequences on the adjudicated subset of disputed lines."""
import json
import re
import cv2
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
import torch
from fraktur_ocr.enhance import enhance
from fraktur_ocr.layout.crops import crop
from .cg_check import process
from .cg_release import ROOT, HASHES, load, gp


def digits(text):
    return re.findall(r'\d+',text)


def inputs():
    for file in sorted(Path('tmp/phase-m').glob('page*/reading.json')):
        sample=json.loads(file.read_text())
        folder=Path('tmp/phase-l')/file.parent.name
        page=json.loads((folder/'trace.json').read_text())
        assert page['source_sha256']==sample['sha256']
        with Image.open(page['source']) as scan:
            raw=np.asarray(scan.convert('L'))
        with TemporaryDirectory(dir='tmp') as work:
            gray=cv2.imread(str(enhance(Path(page['source']),Path(work))),0)
        for j,view in enumerate(page['views']):
            rows=[r for r in sample['rows'].values() if 'context_vote' in r and r['status'] in ('amended','confirmed') and page['lines'][r['id']]['view']==j]
            if not rows:
                continue
            with np.load(folder/f'view{j}.npz') as data:
                _,cc,stats,_=cv2.connectedComponentsWithStats(data['lines'])
                assert np.array_equal(cc,data['cc'])
            x,u=view['left'],view['right']
            for r in rows:
                line=page['lines'][r['id']]
                (a,b,c,d),enh,orig=crop(gray[:,x:u],cc,stats,line['components'],original=raw[:,x:u])
                assert [x+a,b,x+c,d]==r['box']
                yield dict(id=f"{file.parent.name}:{r['id']}",ref=r['text'],**r['raw']),enh,process(Image.fromarray(orig),0,True)


if __name__=='__main__':
    torch.set_num_threads(4)
    rows,enh,levels=zip(*inputs())
    assert len(rows)==61
    import sys
    date=sys.argv[1] if len(sys.argv)>1 else '2025-05-14'
    model=load(ROOT/date,HASHES[date])
    for name,crops in [('enh',enh),('levels',levels)]:
        for r,(txt,_) in zip(rows,gp.recognize(crops,*model),strict=True):
            r[name]=txt
    for name in ('german_print','eynollah','enh','levels'):
        print(name,sum(digits(r[name])==digits(r['ref']) for r in rows))
    for name in ('enh','levels'):
        votes=[r for r in rows if digits(r[name]) in (digits(r['german_print']),digits(r['eynollah']))]
        print(name,'agrees with one',len(votes),'right',sum(digits(r[name])==digits(r['ref']) for r in votes))
    (ROOT/date/'disputes.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
