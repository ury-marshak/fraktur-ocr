"""Small native page windows for interactive inspection before cropping."""
from pathlib import Path
import json
import cv2
from PIL import Image
from .tones import OUT,variants

SAMPLES={'10':[58,151,165], '09':[56,71,18], '02':[43,138], '21':[256,470], '19':[46,240], '20':[36,104]}


def run(early_only=False):
    result={}
    for n,ids in SAMPLES.items():
        trace=json.loads((Path('tmp/phase-l')/('page'+n)/'trace.json').read_text())
        page=OUT/'detail'
        page.mkdir(exist_ok=True)
        with Image.open(trace['source']) as im: raw=im.convert('L')
        # Derive all previews from full pages; don't threshold at crop edges.
        import numpy as np
        for arm,image in variants(np.asarray(raw),cv2.imread(str(OUT/f'{n}-A1.png'),0),early_only=early_only):
            for i in ids:
                key=n+'_'+str(i)
                row=trace['lines'][i]
                x,y,r,b=row['box']
                x,y=max(0,x-55),max(0,y-125)
                r,b=min(raw.width,r+55),min(raw.height,b+125)
                result[key]=dict(x=x,y=y,box=row['box'],text=row['text'])
                factor=2 if arm=='high' else 1
                part=image[y*factor:b*factor,x*factor:r*factor]
                assert cv2.imwrite(str(page/f'{key}-{arm}.png'),part)
        print(n,flush=True)
    (OUT/'details.json').write_text(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
