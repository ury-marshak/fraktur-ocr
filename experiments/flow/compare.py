"""Compare independent layout evidence against frozen L3/M without changing either."""
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path('tmp/flow')


def polygon(r):
    x,y,u,v = r['bbox']
    return np.int32(r.get('polygon') or [[x,y],[x,v],[u,v],[u,y]])


def assign(rows, regions):
    polys = [polygon(r) for r in regions]
    matches = {}
    for i, row in rows.items():
        x,y,u,v = row['box']
        center = ((x+u)/2,(y+v)/2)
        hits = [j for j, poly in enumerate(polys) if regions[j]['label'] not in ('image','picture','table')
                and cv2.pointPolygonTest(poly, center, False) >= 0]
        if hits:
            matches[int(i)] = max(hits, key=lambda j:regions[j]['score'])
    return matches


def draw(scan, regions, file):
    with Image.open(scan) as im:
        im.thumbnail((1900,2200))
        canvas = im.convert('RGB')
    with Image.open(scan) as im:
        scale = np.array([canvas.width/im.width, canvas.height/im.height])
    pen = ImageDraw.Draw(canvas,'RGBA')
    for j,r in enumerate(regions):
        points = [tuple(z) for z in (polygon(r)*scale).astype(int).tolist()]
        color = (195,53,26) if r['label'] in ('image','picture','table') else (0,97,152)
        pen.polygon(points, fill=color+(25,), outline=color+(240,), width=2)
        tag = str(j+1)+' '+r['label']
        pos = tuple((np.array(r['bbox'][:2])*scale).astype(int).tolist())
        font = ImageFont.load_default(size=14)
        pen.rectangle(pen.textbbox(pos,tag,font=font),fill=color+(235,))
        pen.text(pos,tag,font=font,fill='white')
    canvas.save(file,quality=92)


def main():
    html=['''<!doctype html><meta charset=utf-8><title>Layout pilot</title>
    <style>body{background:#1e2929;color:white;font:16px system-ui;margin:16px}a{color:#9edbd1}nav{position:sticky;top:0;background:#1e2929;padding:12px}div{display:flex;gap:1%}img{width:49.5%;height:auto;align-self:start}h3{scroll-margin:70px}</style>
    <nav>PP-DocLayoutV3 (left, reading rank) · Heron (right, ID only) · click to enlarge　''']
    models = {name:{Path(im['file']).parent.name:im['regions'] for im in json.loads((OUT/(name+'.json')).read_text())['images']} for name in ('pp','heron')}
    html.extend(f'<a href="#{k}">{k[-2:]}</a>　' for k in models['pp'])
    html.append('</nav><p>Blue: text-like regions. Red: artwork or table. These are model proposals, not OCR line masks.</p>')
    table = []
    for page in models['pp']:
        root = Path('tmp/phase-m')/page
        data = json.loads((root/'reading.json').read_text())
        pairs = [(e['left'],e['right']) for p in data['passages'] for e in p['seams'] if e['cross']]
        html.append(f'<h3 id="{page}">{page} · {len(data["rows"])} L3 lines</h3><div>')
        for name, pages in models.items():
            regions = pages[page]
            if name=='pp':
                regions.sort(key=lambda r:r['reading_order'])
            matches = assign(data['rows'],regions)
            counts = Counter()
            for l,r in pairs:
                if l not in matches or r not in matches:
                    result = 'missing'
                elif matches[l] == matches[r]:
                    result = 'same'
                elif name=='heron':
                    result = 'separate'
                else:
                    gap = matches[r]-matches[l]
                    result = 'next' if gap==1 else 'later' if gap>1 else 'reversed'
                counts[result] += 1
                print(page,name,l,r,result)
            table.append(dict(page=page,model=name,centers=len(matches),total=len(data['rows']),pairs=counts))
            path = OUT/f'{page}-{name}.jpg'
            draw(root/'scan.jpg',regions,path)
            html.append(f'<a style="display:contents" href="{path.name}"><img src="{path.name}"></a>')
        html.append('</div>')
    (OUT/'index.html').write_text(''.join(html))
    (OUT/'results.json').write_text(json.dumps(table,indent=2))
    for name in models:
        rows = [r for r in table if r['model']==name]
        print(name,sum(r['centers'] for r in rows),sum((r['pairs'] for r in rows),Counter()))


if __name__ == '__main__':
    main()
