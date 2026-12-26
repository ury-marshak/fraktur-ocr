"""Review-only horizontal recrop of long lines: preserve original masked pixels."""
from tempfile import TemporaryDirectory
from pathlib import Path
import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance
from fraktur_ocr.pipeline import eynollah, enhance, crop
from fraktur_ocr.recognition.mlx_eynollah import Eynollah
from fraktur_ocr.review import normalize
from .prepare import L, OUT, read, save


def clip_right(box, boxes):
    x,y,r,b=box
    w,h=r-x,b-y
    # Require matching left edge, row center and at least half the old width.
    hits=[u for a,t,u,v in boxes if abs(a-x)<h and abs(t+v-y-b)<.55*h
          and u-a>=.5*w and u<r-h]
    return max(hits)+3 if hits else r


def main():
    ledger=read(Path(__file__).with_name('review.json'))
    inputs=[]
    checks=[]
    for page,q in read(OUT/'budget-4.json')['pages'].items():
        root=L/page
        trace=read(root/'trace.json')
        boxes=read(Path('tmp/folio')/f'{page}-links.json')['boxes']
        for i in q['narrow']:
            row=trace['lines'][i]
            x,y,r,b=row['box']
            if r-x < 10*(b-y):continue
            stop=clip_right(row['box'],boxes)
            if stop>=r:continue
            view=trace['views'][row['view']]
            with np.load(root/f"view{row['view']}.npz") as z:
                _,cc,stats,_=cv2.connectedComponentsWithStats(z['lines'])
                assert np.array_equal(z['cc'],cc)
            source=Path(trace['source'])
            with TemporaryDirectory(dir='tmp') as work:
                gray=cv2.imread(str(enhance(source,Path(work))),0)
            with Image.open(source) as im:raw=np.asarray(im.convert('L'))
            sl=np.s_[:,view['left']:view['right']]
            (a,t,u,v),enh,pixels=crop(gray[sl],cc,stats,row['components'],original=raw[sl])
            assert [a+view['left'],t,u+view['left'],v]==row['box']
            inputs.append((0,None,enh.crop((0,0,stop-x,b-y)),pixels[:,:stop-x]))
            checks.append(dict(page=page,id=i,before=row['text'],old=r,new=stop))
    model=Eynollah(mx.float32)
    for check,(text,_) in zip(checks,eynollah(inputs,lambda tiles:model.predict(tiles,signals=True)),strict=True):
        check['after']=text
        ref=ledger.get(check['page'][-2:],{}).get('lines',{}).get(str(check['id']))
        if ref:
            check['edits']=[distance(normalize(ref['text']),normalize(t)) for t in (check['before'],text)]
        print(check)
    save(OUT/'trim.json',checks)


if __name__=='__main__':main()
