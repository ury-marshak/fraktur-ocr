"""Descriptive agreement and review crops, not ground truth."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

OUT = Path('tmp/bonn_layout')
TEXT = {1,3,4,5,9}


def components(mask, step, length, vertical=False):
    labels, _ = ndi.label(mask, np.ones((3,3)))
    for y, x in ndi.find_objects(labels):
        box = [x.start*step,y.start*step,x.stop*step,y.stop*step]
        w,h = box[2]-box[0], box[3]-box[1]
        if vertical:
            w,h = h,w
        if w >= length and w >= 5*h:
            yield box


def check(page):
    root = Path(f'tmp/phase-m/page{page}')
    data = json.loads((root/'reading.json').read_text())
    rows = {i:r['box'] for i,r in data['rows'].items()}
    seg = np.array(Image.open(OUT/f'{page}-layout.png'))
    print(page,'text area', np.bincount(seg.ravel(),minlength=10)[list(TEXT)].sum()/seg.size)
    prob = np.array(Image.open(OUT/f'{page}-base.png'))
    peaks = (prob >= 128) & (prob == ndi.maximum_filter1d(prob,5,axis=0))
    info = {}
    for i,(x,y,u,v) in rows.items():
        label = int(seg[(y+v)//2,(x+u)//2])
        strip = peaks[y//2:(v+1)//2,x//2:(u+1)//2]
        support = strip.any(axis=0).mean()
        info[i] = dict(label=label, baseline=round(float(support),4))
    print(page, len(rows),Counter(t['label'] for t in info.values()),
          'text/base/both',sum(t['label'] in TEXT for t in info.values()),
          sum(t['baseline']>=.5 for t in info.values()),
          sum(t['label'] in TEXT and t['baseline']>=.5 for t in info.values()))
    seams = []
    for p in data['passages']:
        for e in p['seams']:
            if not e['cross']:
                continue
            a,b = str(e['left']),str(e['right'])
            centers = [((x+u)//2,(y+v)//2) for x,y,u,v in (rows[a],rows[b])]
            xx,yy = np.linspace(*centers,num=10000,dtype=int).T
            sep = sorted(set(seg[yy,xx].tolist()) & {6,7})
            print(a,b,info[a],info[b],sep)
            seams.append([a,b,sep])
    # Ask for continuous horizontal evidence *outside* even padded frozen boxes.
    outside = peaks.copy()
    for x,y,u,v in rows.values():
        outside[max(0,y//2-5):v//2+6,max(0,x//2-5):u//2+6] = False
    gaps = list(components(ndi.binary_dilation(outside, np.ones((3,3))),2,100))
    gaps.sort(key=lambda box:box[0]-box[2])
    joint = [box for box in gaps if int(seg[max(0,(box[1]+box[3])//2-12), (box[0]+box[2])//2]) in TEXT]
    print('joint extras',len(joint),joint[:3])
    separators = {k:list(components(seg==k,1,120,k==6)) for k in (6,7)}
    print('separators',[(k,len(v),v[:4]) for k,v in separators.items()], 'extras',len(gaps),gaps[:4])
    (OUT/f'{page}.json').write_text(json.dumps(dict(rows=info,gaps=gaps,joint=joint,separators=separators,seams=seams),indent=1))
    scan = Image.open(root/'scan.jpg').convert('L')
    for name,boxes in [('gaps',gaps),('joint',joint)]:
        sheet = Image.new('RGB',(760,100*max(1,min(10,len(boxes)))),'white')
        for j,(x,y,u,v) in enumerate(boxes[:10]):
            crop = scan.crop((x-30,y-49,u+30,v+20))
            crop.thumbnail((715,99))
            sheet.paste(crop,(42,100*j))
            ImageDraw.Draw(sheet).text((2,100*j+30),str(j),fill='black')
        sheet.save(OUT/f'{page}-{name}.jpg',quality=93)
    scan.thumbnail((600,800))
    preview = scan.convert('RGB')
    draw = ImageDraw.Draw(preview)
    for k,boxes in separators.items():
        for box in boxes:
            draw.rectangle(tuple(np.array(box)*scan.width/seg.shape[1]),outline='red' if k==6 else 'blue',width=2)
    preview.save(OUT/f'{page}-sep.jpg')


for page in ('09','10','21','19'):
    if (OUT/f'{page}-layout.png').exists():
        check(page)
