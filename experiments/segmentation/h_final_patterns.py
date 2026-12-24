"""Frozen 35% vs 40% comparison, only on the four validation pattern sheets."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from h0 import load,window,sha,CORPUS
from h_simple import merge,lines,align
from h1_plan import axis
from fraktur_ocr.enhance import enhance

OUT=Path('tmp/H/final')
# Side blocks: x extents and first/last row centers on 1:4 previews.
SIDE={
'bazar-1888-137':[(78,472,494,720,27),(84,476,792,860,9),(87,293,1028,1114,11)],
'bazar-1898-109':[(94,488,556,796,32),(98,364,1052,1136,12)],
'1897-02_page15':[(102,497,363,435,9),(102,624,666,728,8),(409,626,981,1062,10),
                  (102,290,191,262,7),(102,390,295,354,6),(102,330,482,575,9)],
'1918-06_page18':[(52,222,97,168,9),(50,215,459,539,10),(49,216,574,646,9),
                  (282,458,106,133,4),(282,454,320,347,4),(278,449,562,633,9),
                  (277,449,735,762,4),(50,267,75,75,1),(52,267,189,189,1),(50,266,440,440,1),
                  (49,265,554,554,1),(280,496,167,167,1),(280,495,232,232,1),(280,495,298,298,1),
                  (278,495,372,372,1),(278,495,455,455,1),(278,495,539,539,1)]}
# Bottom rows: x at 1:8, y relative to final 1000 pixels of original.
BOTTOM={
'bazar-1888-137':[(121,246,236,655,13),(295,464,290,637,11),(516,685,258,603,11),
                  (736,905,264,575,10),(956,1125,197,544,11)],
'bazar-1898-109':[(51,246,476,660,8),(279,475,198,433,10),(507,701,236,551,13),
                  (733,876,329,460,6),(958,1154,239,344,5),(958,1154,500,606,5)]}


def bands(blocks,xscale,yscale,dx,dy):
    for x,r,start,end,n in blocks:
        step=(end-start)/(n-1) if n>1 else 9
        for i in range(n):
            c=dy+(start+i*step)*yscale;half=.5*step*yscale
            yield [dx+x*xscale,round(c-half),dx+r*xscale,round(c+half)]


def main():
    manifest={Path(r['file']).stem:r for r in csv.DictReader((CORPUS/'validation.tsv').open(),delimiter='\t') if r['category']=='pattern'}
    assert set(manifest)==set(SIDE)
    refs={}
    for name,p in manifest.items():
        w,h=int(p['width']),int(p['height']);dx=w-3000 if w>12000 else 0
        refs[name]={'side':list(bands(SIDE[name],4,4,dx,0)),'bottom':list(bands(BOTTOM.get(name,[]),8,1,0,h-1000))}
    (OUT/'references.json').write_text(json.dumps(refs,indent=1))
    predict,_=load('eynollah');rows=[]
    for name,p in manifest.items():
        src=CORPUS/p['file'];assert sha(src)==p['sha256']
        level=OUT/(name+'-levels.png')
        if not level.exists():level=enhance(src,OUT)
        im=Image.open(level).convert('L');gray=np.asarray(im);w,h=im.size
        cache=OUT/(name+'.json');data=json.loads(cache.read_text()) if cache.exists() else {}
        def view(x,r):
            key=f'{x}-{r}'
            if key not in data:
                data[key]=window(predict,im,(x,0,r,h));cache.write_text(json.dumps(data))
            return data[key]
        full=view(0,w)
        for pct in (35,40):
            views=[(x,r,view(x,r)) for x,r in axis(w,4,pct/100)]
            merged=merge(lines(full),[(x,r,lines(v)) for x,r,v in views],w,gray=gray,prefer_strips=True)
            dets=[dict(kind='line',box=b) for _,b,*_ in merged]
            for area,targets in refs[name].items():
                if not targets:continue
                hits=align(targets,dets)
                row=dict(page=name,width=pct,area=area,matched=len(hits),total=len(targets),boxes=len(dets),seconds=round(full['seconds']+sum(v['seconds'] for _,_,v in views),2))
                rows.append(row);print(row,flush=True)
                dx=w-3000 if area=='side' and w>12000 else 0;dy=h-1000 if area=='bottom' else 0
                crop=im.crop((dx,dy,w if area=='bottom' else dx+3000,h if dy else 4800))
                crop=crop.resize((crop.width//2,crop.height//2)).convert('RGB');draw=ImageDraw.Draw(crop)
                for i,(x,t,r,b) in enumerate(targets):
                    draw.rectangle(((x-dx)//2,(t-dy)//2,(r-dx)//2,(b-dy)//2),outline='#00835b' if i in hits else '#ed3030',width=2)
                crop.save(OUT/f'{name}-{area}-{pct}.jpg',quality=92)
    with (OUT/'results.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
    doc=['<meta charset=utf-8><title>Pattern validation</title><style>body{font:17px system-ui;margin:3%}img{width:49%}a{color:#284966}</style><h1>Four-strip validation</h1><p>Left: 35%. Right: 40%. Green = matched reference row, red = missed at IoU 0.5. Click to enlarge. <a href="results.tsv">Data</a></p>']
    for row in rows:
        name,area,pct=row['page'],row['area'],row['width'];file=f'{name}-{area}-{pct}.jpg'
        if pct==35:doc.append(f'<h2>{name} · {area}</h2>')
        doc.append(f'<a href="{file}"><img src="{file}" alt="{pct}%"></a>')
    (OUT/'index.html').write_text(''.join(doc))


if __name__=='__main__':main()
