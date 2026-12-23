"""Compare page06.json to its supplied text, aligned by printed line."""
import base64,csv,io,json,re,sys
from pathlib import Path
from html import escape
from PIL import Image
from rapidfuzz.distance import Levenshtein as lev

out=Path('tmp/page06')
rows=json.loads((out/'page06.json').read_text())['lines']
source=Path(sys.argv[1]).read_text().splitlines()
refs={int(n):s for n,s in csv.reader(open('page06-reference.tsv'),delimiter='\t')}
# Supplied file, 1-based lines. Split merged captions and rejoin the displaced D.
lines=[None,*source]
parts={}
for n,sep in [(20,' 1P:'),(21,' 4.8 G'),(22,' L- 73.'),(102,' und den '),(147,' BZwi'),(148,' gruppen ')]:
    j=lines[n].index(sep);parts[n]=lines[n][j:].strip();lines[n]=lines[n][:j]
lines[33]=lines[34]+lines[33]
ids=[0,*range(1,34),*range(35,47),*range(51,75),*range(83,114),*range(116,121),79,121,80,122,123,*range(126,151),22,102,0,0,77,78,0,0,*range(47,51),124,125,147,148,76,81,82,155]


def norm(t):
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)


def highlight(a,b):
    chunks=[[],[]]
    for op,i,j,k,l in lev.opcodes(a,b):
        for side,val in enumerate([a[i:j],b[k:l]]):
            chunks[side].append(escape(val) if op=='equal' else '<mark>'+escape(val.replace(' ','·'))+'</mark>')
    return [''.join(c) for c in chunks]


pairs=[];im=Image.open(out/'deskewed.png')
for row,n in zip(rows,ids,strict=True):
    cap=row['id'].startswith('cap');a=row['text'];b=lines[n] or ''
    if (cap and n==22) or (not cap and n in (102,147,148)): b=parts[n]
    pairs.append((row,n,a,b))
assert set(refs)<=set(ids)
for label,subset in [('all',pairs),('body',[p for p in pairs if not p[0]['id'].startswith('cap')]),('captions',[p for p in pairs if p[0]['id'].startswith('cap')])]:
    aligned=[(norm(a),norm(b)) for _,n,a,b in subset if n]
    print(label,len(aligned),'equal',sum(a==b for a,b in aligned),'edits',sum(lev.distance(a,b) for a,b in aligned),'chars',sum(len(b) for a,b in aligned))
for label,subset in [('sample',refs),('body',[n for n in refs if n not in (77,78)])]:
    total=sum(len(norm(refs[n])) for n in subset)
    for k in (2,3):
        edits=[lev.distance(norm(refs[p[1]]),norm(p[k])) for p in pairs if p[1] in subset]
        print(label,k,len(edits),total,sum(edits),sum(edits)/total,edits.count(0))
html=['''<!doctype html><meta charset="utf-8"><title>Page 30 · OCR comparison</title><style>body{max-width:1050px;margin:2em auto;padding:0 1em;color:#183046;font:18px/1.4 system-ui}article{border-top:1px solid #abc;padding:16px 0}img{display:block;max-width:100%;margin:10px 0}b{display:inline-block;width:130px;font-size:15px}small{color:#566877}mark{background:#ffdf99}aside{background:#e0f6ef}body.diff .same{display:none}body.checked article:not(.verified){display:none}</style><h1>April 1896 · Printed page 30</h1><p>Deskewed scan, then both readings in article order. Gold shows differences after normalizing long ſ, double hyphens, -- as an em dash, repeated spaces and fraction spacing. A dot in gold denotes a space. Text is displayed with original spelling below each crop; highlights use normalized text. Green rows are visual checks, not publisher ground truth.</p><label><input type=checkbox onchange="document.body.classList.toggle('diff')"> Differences only</label> · <label><input type=checkbox onchange="document.body.classList.toggle('checked')"> Visually checked sample only</label>''']
with (out/'comparison.tsv').open('w') as f:
    writer=csv.writer(f,delimiter='\t');writer.writerow(['region','supplied_line','german_print','supplied_segment','normalized_distance','visual_reference','gp_errors','supplied_errors'])
    for row,n,a,b in pairs:
        x,y=norm(a),norm(b);ref=refs.get(n,'');d=lev.distance(x,y) if n else ''
        writer.writerow([row['id'],n or '',a,b,d,ref,*[lev.distance(norm(ref),v) if ref else '' for v in (x,y)]])
        buf=io.BytesIO();im.crop(row['bbox']).save(buf,format='PNG');src=base64.b64encode(buf.getvalue()).decode()
        h1,h2=highlight(x,y) if n else (escape(x),'No aligned text')
        cls=('same ' if x==y else '')+('verified' if ref else '')
        html.append(f'<article class="{cls}"><small>{row["id"]} · supplied line {n or "—"}</small><img src="data:image/png;base64,{src}"><div><b>German Print</b>{h1}</div><div><b>Supplied</b>{h2}</div>')
        if ref:html.append(f'<aside><b>Visual check</b>{escape(ref)}</aside>')
        html.append(f'<details><summary>Original strings</summary>{escape(a)}<br>{escape(b)}</details></article>')
(out/'comparison.html').write_text('\n'.join(html))
