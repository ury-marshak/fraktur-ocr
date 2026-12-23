"""Evaluate after detection. No reference crop is passed to an automatic method."""
import csv,json,sys
from html import escape
from pathlib import Path
import cv2
import numpy as np
from heldout_regions import boxes,source
from benchmark_resolution import norm,Levenshtein

root=Path('tmp/expB')
refs={(int(y),k):s.split('|') for y,k,s in csv.reader(open('heldout-reference.tsv'),delimiter='\t')}
# Interior illustration patches manually marked on the same 700px previews.
negative={1897:(275,99,399,276),1898:(88,249,196,386),1899:(301,104,444,206),
1904:(104,367,499,792),1905:(117,427,250,705),1906:(107,193,301,453),
1907:(256,67,466,157),1909:(330,545,401,686),1910:(424,110,539,315),
1912:(258,120,340,337),1917:(83,164,344,506),1919:(118,124,230,401)}
methods=sys.argv[1:] or ['B1','B2','B3','B4','B5','B6']
labels={'B0':'Manual (prior run)','B1':'Early regions','B2':'Full model','B3':'Integrated','B4':'DocLayout-YOLO','B5':'OCRopus','B6':'No regions'}
rows=[];pages=[];details=[]

def score(year,k,m,lines,coverage=None):
    ref=norm(' '.join(refs[year,k]));s=norm(' '.join(r['text'] for r in lines))
    rows.append(dict(year=year,kind=k,method=m,expected=len(refs[year,k]),detected=len(lines),
                     chars=len(ref),edits=Levenshtein.distance(ref,s),ink_coverage=coverage,
                     region_count=len({r.get('region') for r in lines}),reference=ref,text=s))


def overlay(year,m,img,regions,lines):
    bg=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR);factor=img.shape[1]/2000
    ids=cv2.resize(regions,(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)
    colors=np.random.default_rng(7).integers(50,250,(int(ids.max())+1,3),dtype='uint8')
    tinted=cv2.addWeighted(bg,.68,colors[ids],.32,0);bg[ids>0]=tinted[ids>0]
    for rid in np.unique(ids)[1:]:
        x,y,w,h=cv2.boundingRect((ids==rid).astype('B'))
        cv2.putText(bg,str(rid),(x,max(y,12)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,30,80),1,cv2.LINE_AA)
    for r in lines:
        x,y,u,v=[round(t*r['factor']) for t in r['box']]
        cv2.rectangle(bg,(x,y),(u,v),(20,145,10) if r['text'].strip() else (0,0,255),1)
    for rect,c in zip([*boxes[year],negative[year]],[(220,50,5),(220,50,5),(0,0,225)]):
        x,y,u,v=[round(t*img.shape[1]/700) for t in rect];cv2.rectangle(bg,(x,y),(u,v),c,2)
    cv2.imwrite(str(root/str(year)/f'{m}.jpg'),bg,[cv2.IMWRITE_JPEG_QUALITY,87])


for year,pair in boxes.items():
    d=root/str(year);im=source(year);s=im.width/700
    preview=cv2.resize(np.asarray(im),(1200,round(im.height*1200/im.width)),interpolation=cv2.INTER_AREA)
    old=json.loads((Path('tmp/heldout')/str(year)/'ocr.json').read_text())['joined']
    for k in old:score(year,k,'B0',old[k])
    for m in methods:
        regions=cv2.imread(str(root/m/f'{year}.png'),-1);lines=json.loads((d/f'{m}.json').read_text())
        for r in lines:r['factor']=1200/im.width
        overlay(year,m,preview,regions,lines)
        if m=='B3':
            transcript=[];last=None
            for row in lines:
                if last!=row['region'] and transcript:transcript.append('')
                transcript.append(row['text']);last=row['region']
            (d/'B3.txt').write_text('\n'.join(transcript)+'\n')
        def cut(rect):
            l,t,u,v=[round(a*2000/700) for a in rect];return regions[t:v,l:u]
        pages.append(dict(year=year,method=m,regions=len(np.unique(regions[regions>0])),lines=len(lines),
                          illustration=float(np.mean(cut(negative[year])>0))))
        for k,rect in zip(('body','cap'),pair):
            l,t,u,v=[a*s for a in rect];selected=[]
            for r in lines:
                x,y,b,c=r['box']
                # Keep whole crossing lines so cross-column joins are penalized.
                if t<=(y+c)/2<v and min(u,b)-max(l,x)>=.5*min(b-x,u-l):selected.append(r)
            patch=cut(rect);ink=cv2.resize(np.asarray(im.crop(tuple(round(a) for a in (l,t,u,v)))),(patch.shape[1],patch.shape[0]))<156
            score(year,k,m,selected,float(np.mean(patch[ink]>0)))
    links=' '.join(f'<a href="{year}/{m}.jpg">{m}</a>' for m in methods)
    links+=f' · <a href="{year}/B3.txt">B3 text</a>'
    details.append(f'<h2 id="y{year}">{year} · overlays {links}</h2>')
    for k in ('body','cap'):
        details.append(f'<h3>{k}</h3><img src="../heldout/{year}/{k}.png"><pre>{escape(chr(10).join(refs[year,k]))}</pre>')
        for r in rows[-2*(len(methods)+1):]:
            if r['kind']==k:details.append(f'<details><summary>{r["method"]}: {r["edits"]} edits · {r["detected"]}/{r["expected"]} lines</summary><pre>{escape(r["text"])}</pre></details>')
for name,records in [('scores',rows),('pages',pages)]:
    with (root/f'{name}.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0],delimiter='\t');w.writeheader();w.writerows(records)
html=['''<!doctype html><meta charset=utf-8><title>Automatic layout · B</title><style>body{font:16px system-ui;max-width:1100px;margin:2em auto;color:#213342}td,th{border-bottom:1px solid #ccc;padding:.45em;text-align:right}a{padding:.3em}summary{cursor:pointer;padding:.3em}img{max-width:100%}pre{white-space:pre-wrap}h2{border-top:1px solid #bbb;padding-top:1em}</style><h1>Experiment B · 12 issues</h1><p>24 held-out blocks, including missing and extra OCR text. B0 is the prior manually cropped experiment, not a whole-page run. B6 joins across a single page-wide region. Ink = average fraction of dark sample pixels inside text masks. Art = average area classified as text in 12 illustration patches. Neither is full-page accuracy.</p><table><tr><th>Method<th>Body edits<th>Caption edits<th>Total<th>CER<th>Lines / 98<th>Wrong counts<th>Ink<th>Art<th>All lines</tr>''']
for m in ['B0']+methods:
    a=[r for r in rows if r['method']==m];p=[r for r in pages if r['method']==m];e=sum(r['edits'] for r in a)
    vals=[m+' '+labels[m],*[sum(r['edits'] for r in a if r['kind']==k) for k in ('body','cap')],e,f"{e/sum(r['chars'] for r in a):.2%}",sum(r['detected'] for r in a),sum(r['detected']!=r['expected'] for r in a)]
    if p:vals.extend([f"{np.mean([r['ink_coverage'] for r in a]):.1%}",f"{np.mean([r['illustration'] for r in p]):.1%}",sum(r['lines'] for r in p)])
    print(*vals);html.append('<tr>'+''.join(f'<td>{v}' for v in vals)+'</tr>')
html.append('</table><p>Overlays: tinted regions with ID numbers, green OCR lines, blue sample boxes, red illustration control. Click a year to compare transcriptions. Numbers below are character edits.</p><table><tr><th>Issue'+''.join(f'<th>{m}' for m in ['B0']+methods)+'</tr>')
html[0]=html[0].replace('<table>', '<p><a href="viewer.html">Compare full-page overlays and OCR side by side</a></p><table>',1)
for y in boxes:
    vals=[sum(r['edits'] for r in rows if r['method']==m and r['year']==y) for m in ['B0']+methods];print(y,*vals)
    html.append(f'<tr><td><a href="#y{y}">{y}</a>'+''.join(f'<td>{v}' for v in vals)+'</tr>')
(root/'comparison.html').write_text('\n'.join(html+['</table>']+details))
