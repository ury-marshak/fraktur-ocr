"""Propose line rectangles without a recognizer, then cache four page treatments."""
import csv, hashlib, json, random, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from experiments.ink.tones import variants
from fraktur_ocr.enhance import enhance

cv2.setNumThreads(2)
root = Path('tmp/corpus60')
out = Path('tmp/mixed')
rows = list(csv.DictReader((root/'manifest.tsv').open(), delimiter='\t'))
identity = ''.join(r['file']+r['sha256'] for r in rows).encode()
assert hashlib.sha256(identity).hexdigest() == 'eb24dbc55f629ed5b5a10fb0ea2a41a6d172977703af237aec72744aabc109c6'
assert [r['split'] for r in rows] == ['development']*40 + ['validation']*20


def candidates(a, i):
    mask = cv2.adaptiveThreshold(a,255,0,1,51,30)
    rng = random.Random(i)
    found = []
    for width in [23,14,32]:
        joined = cv2.dilate(mask,np.ones((2,width),'B'))
        for contour in cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h = cv2.boundingRect(contour)
            if not (16 <= h <= 65 and 210 < w < 1300 and 7 < w/h < 43): continue
            if not .10 < mask[y:y+h,x:x+w].mean()/255 < .48: continue
            pad = max(3,h//7)
            box = [x+width//2-5,max(0,y-pad),x+w-width//2+6,min(len(a),y+h+pad-1)]
            if any(abs(b[1]-box[1]) < 12 and b[0]<box[2] and box[0]<b[2] for b in found): continue
            found.append(box)
    rng.shuffle(found)
    return (sorted(found,key=lambda b:-(b[2]-b[0]))[:2] + [b for b in found if b[2]-b[0]<550][:5] + found[:10])


def prepare(i, mode):
    row = rows[i-1]
    path = root/row['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    folder = out/str(i)
    folder.mkdir(parents=True,exist_ok=True)
    raw = cv2.imread(str(path),0)
    rotate = {9:cv2.ROTATE_90_CLOCKWISE,39:cv2.ROTATE_90_COUNTERCLOCKWISE}.get(i)
    if rotate is not None: raw = cv2.rotate(raw,rotate)
    coords = folder/'boxes.json'
    if mode=='sample':
        manual = {9:[[1460,3020,2280,3110]],24:[[450,3050,2170,3175]]}
        boxes = manual[i] if i in manual else candidates(raw,i)
        coords.write_text(json.dumps(boxes))
        size = max([1360]+[r-l+50 for l,t,r,b in boxes])
        sheet = Image.new('L',(size, sum(b[3]-b[1]+9 for b in boxes)+22),255)
        draw = ImageDraw.Draw(sheet)
        draw.text((0,0),row['file'],0)
        y = 20
        for n,(l,t,r,b) in enumerate(boxes):
            draw.text((0,y),f'{i}.{n}',0)
            sheet.paste(Image.fromarray(raw[t:b,l:r]),(42,y))
            y += b-t+9
        sheet.save(folder/'view.png')
    else:
        frozen = json.loads(Path(__file__).with_name('boxes.json').read_text())
        boxes = {k.split('.')[1]:v for k,v in frozen.items() if k.startswith(f'{i}.')}
        if not boxes: return
        tmp = enhance(path,folder)
        enhanced = cv2.imread(str(tmp),0)
        tmp.unlink()
        if rotate is not None: enhanced = cv2.rotate(enhanced,rotate)
        # Pinned local scans only. Parent Sauvola may crop a 201 MP in-memory tile.
        Image.MAX_IMAGE_PIXELS = 220_000_000
        for arm, page in variants(raw,enhanced):
            for n,(l,t,r,b) in boxes.items():
                if not cv2.imwrite(str(folder/f'{n}-{arm}.png'),page[t:b,l:r]):
                    raise OSError(f'Failed to write {i}.{n}-{arm}')
            if arm=='A3': break
    print(i,len(boxes),flush=True)


if __name__=='__main__':
    out.mkdir(exist_ok=True)
    for i in range(int(sys.argv[2]),int(sys.argv[3])+1): prepare(i,sys.argv[1])
