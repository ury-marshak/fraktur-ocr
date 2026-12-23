"""Phase C: freeze winner on the first 92; compare raw line edits on 98 other lines."""
import csv,json,re,sys
from html import escape
from pathlib import Path
from collections import Counter,defaultdict
from rapidfuzz.distance import Levenshtein as lev
import cv2,numpy as np

root=Path('tmp/phaseC')
read=lambda path:json.loads(path.read_text())
refs=read(Path('tmp/expC/reference.json'));texts=read(root/'texts.json');plans=read(root/'plans.json')
keys=list(texts);train=keys[:92];test=keys[92:];assert set(keys)==set(refs) and all(refs[k]['dataset']=='initial' for k in train)
names=['Nearest','Bilinear','Bicubic','Lanczos4','Area','Split 512','Split 460','Adaptive fit','Word gaps','Relaxed 512','Relaxed 460','German Print MLX']
gp=read(Path('tmp/expC/C0.json'))
for k in keys:texts[k].append(gp[k]['text'])
def norm(t):
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)
truth={k:norm(refs[k]['text']) for k in keys}
def err(k,a):return lev.distance(truth[k],norm(texts[k][a]))
score=[sum(err(k,a) for k in train) for a in range(11)]
choice=score.index(min(score));selection=dict(initial=score,chosen=names[choice]);print(selection)
lock=root/'selection.json'
if lock.exists():assert read(lock)==selection
else:lock.write_text(json.dumps(selection,indent=2))
if '--select' in sys.argv:sys.exit()
def save(name,data):
    with (root/(name+'.tsv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t');w.writeheader();w.writerows(data)
metrics=[];lines=[]
for subset,ids in [('initial',train),('validation',test),('combined',keys)]:
    for a,name in enumerate(names):
        nums=lambda s:re.findall(r'\d+(?:[.,]\d+)?|\b[IVXLCDM]+\b|[¼½¾]',s)
        def edits(fn):return sum(lev.distance(fn(truth[k]),fn(norm(texts[k][a]))) for k in ids)
        e=sum(err(k,a) for k in ids);nc=sum(len(truth[k]) for k in ids);we=edits(str.split);nw=sum(len(truth[k].split()) for k in ids)
        delta=[err(k,a)-err(k,0) for k in ids]
        r=dict(subset=subset,arm=name,chars=nc,edits=e,CER=round(100*e/nc,3),word_edits=we,WER=round(100*we/nw,3),exact=sum(not err(k,a) for k in ids),better=sum(d<0 for d in delta),worse=sum(d>0 for d in delta),numeric_edits=edits(nums),caption_edits=sum(err(k,a) for k in ids if refs[k]['kind']=='cap'),oracle_with_GP=sum(min(err(k,a),err(k,11)) for k in ids),pieces=sum(len(plans[k][a]) for k in ids) if a<11 else None,changed_inputs=sum(plans[k][a]!=plans[k][0] for k in ids) if a<11 else None)
        metrics.append(r)
for k in keys:
    r=dict(id=k,**refs[k]);
    for a,name in enumerate(names):r.update({name:texts[k][a],name+'_edits':err(k,a)})
    lines.append(r)
save('metrics',metrics);save('lines',lines)
for a in (choice,11):
    patterns=defaultdict(set)
    for k in test:
        x,y=truth[k],norm(texts[k][a]);
        for op,i,j in lev.editops(x,y):patterns[(op,x[i] if op!='insert' else '',y[j] if op!='delete' else '')].add(k[:4])
    print(names[a],[(pat,sorted(years)) for pat,years in patterns.items() if len(years)>1])
html=['''<!doctype html><meta charset=utf-8><title>Phase C · Fit and interpolation</title><style>body{max-width:1160px;margin:auto;font:16px system-ui;color:#18354a;padding:1em}td,th{padding:.5em;border-bottom:1px solid #ddd;text-align:right}td:first-child{text-align:left}table{width:100%;border-collapse:collapse}summary{padding:.6em;margin:3px;background:#edf4f7;cursor:pointer}img{max-width:100%;border:1px solid #ccc}pre{white-space:pre-wrap;font-size:16px}.bad{color:#963514}.selected{background:#dcf6de}</style><h1>Phase C · Fit and interpolation</h1><p>Original grayscale, 10% white padding. One variable changes per arm. Green: selected on 92 original lines. Other 98 lines appeared in previous experiments. Counts are normalized character edits. German Print uses its earlier enhanced input. Open a line to inspect the original and readings; split positions are in original pixels.</p><table><tr><th>Method<th>Initial 92<th>Other 98<th>Total<th>CER<th>WER<th>Perfect<th>Pieces</tr>''']
for a,name in enumerate(names):
    s=[v for v in metrics if v['arm']==name];c=s[-1]
    html.append(f'<tr class="{"selected" if a==choice else ""}"><td>{name}'+''.join(f'<td>{v["edits"]}' for v in s)+f'<td>{c["CER"]}%<td>{c["WER"]}%<td>{c["exact"]}<td>{c["pieces"] or "—"}</tr>')
html.append('</table>')
for k in sorted(keys,key=lambda k:-max(abs(err(k,a)-err(k,0)) for a in range(11))):
    html.append(f'<details><summary>{k} · {escape(refs[k]["text"])}</summary><img loading=lazy src="../binphase/raw/{k}.png">')
    for a,name in enumerate(names):
        cuts=[v['r'] for v in plans[k][a][:-1]] if a<11 else [];e=err(k,a)
        html.append(f'<pre class="{"bad" if e else ""}">{name} [{e}] {"cuts: "+str(cuts) if cuts else ""}\n{escape(texts[k][a])}</pre>')
    html.append('</details>')
(root/'comparison.html').write_text('\n'.join(html))
