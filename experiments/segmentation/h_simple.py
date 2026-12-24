"""Replay add-only recovery against development data. Never read validation images."""

import json
from pathlib import Path
import cv2
from statistics import mean
from PIL import Image, ImageDraw
from h_patterns import align, REF
from h_run import ROOT, PATTERNS, CORPUS
from h_audit import table
from fraktur_ocr.layout.recovery import merge, windows

OUT=ROOT/'simple'


def lines(win):
    l,t,_,_=win['rect']
    return [(1,(x-l,y-t,r-l,b-t),None,None) for d in win['detections'] if d['kind']=='line'
            for x,y,r,b in [d['box']]]


def sheet(items):
    for i in range(0,len(items),40):
        board=Image.new('RGB',(1100,20*72),'white');draw=ImageDraw.Draw(board)
        for j,(name,im) in enumerate(items[i:i+40]):
            x,y=j%2*550,j//2*72
            draw.text((x,y),f'{i+j+1} · {name}',fill='black')
            board.paste(im,(x,y+15))
        board.save(OUT/f'additions-{i//40}.jpg',quality=92)


def main():
    rows=[];items=[];refs=json.loads(REF.read_text());plan=json.loads((ROOT/'plan.json').read_text())
    for name,p in plan.items():
        raw=json.loads((ROOT/'eynollah'/(name+'.json')).read_text())
        gray=cv2.imread('tmp/H0/'+name+'-levels.png',0)
        def arm(k):return [raw[i] for i in p['arms'][k]]
        full=arm('H1a')[0];base=lines(full);w,h=p['size']
        sources={'simple':arm('H2a2')}
        pattern=name in PATTERNS
        if pattern:
            extra=json.loads((OUT/(name+'.json')).read_text())
            sources.update(three=arm('H2a3'),exact=extra['25'],narrow=extra['35'],quarters=extra['40'],wide=extra['45'])
            targets=[box for block in refs[name] for box in block.get('line_boxes',[])]
        else:
            f=Path('tmp/segG/comparisons')/(name+'.json')
            targets=[obj['box'] for n,obj in enumerate(json.loads(f.read_text())['proposals'],1)
                     if obj['windows']>=2 and (name,n) not in {('bazar-1888-486',2),('bazar-1888-486',3),('bazar-1898-083',4)}] if f.exists() else []
        for mode,views in sources.items():
            strips=[(v['rect'][0],v['rect'][2],lines(v)) for v in views]
            if mode in ('simple','quarters'):assert [(l,r) for l,r,_ in strips]==windows(w,mode)
            combined=merge(base,strips,w,gray=gray,prefer_strips=pattern)
            if not pattern:assert [x for x in combined if base and x[0]==1]==base
            baseline_boxes={b for _,b,*_ in base}
            adds=[x[1] for x in combined if x[1] not in baseline_boxes]
            def score(boxes):return len(align(targets,[dict(kind='line',box=b) for b in boxes])) if targets else 0
            rows.append(dict(page=name,mode=mode,pattern=int(pattern),base=len(base),added=len(adds),output=len(combined),targets=len(targets),
                original=score([x[1] for x in base]),raw=score([d['box'] for v in [full,*views] for d in v['detections'] if d['kind']=='line']),
                matched=score([x[1] for x in combined]),seconds=round(sum(v['seconds'] for v in [full,*views]),3)))
            if not pattern and adds:
                with Image.open(CORPUS/p['file']) as im:
                    for box in adds:
                        tile=im.crop(box);tile.thumbnail((540,54));items.append((name,tile))
    sheet(items);table('simple/results.tsv',rows)
    for pattern,mode in sorted({(r['pattern'],r['mode']) for r in rows}):
        group=[r for r in rows if r['pattern']==pattern and r['mode']==mode]
        print(pattern,mode,*(sum(r[k] for r in group) for k in ('base','added','targets','original','raw','matched')),round(mean(r['seconds'] for r in group),2))


if __name__=='__main__':main()
