"""Select on 92 lines only, then disclose the remaining 98 and render a review."""
from margin_run import root,source,rows,np,cv2,Path,json
from rapidfuzz.distance import Levenshtein as lev
from html import escape
import csv,re,sys,os

arms=['A'+str(i) for i in range(8)]
names=['Tight crop','Masked polygon','Deskewed polygon','+10%','+30%','+50%','+70%','+90%']
models={'C0':'German Print','C3':'Eynollah general','C2':'Eynollah Fraktur'}
keys=[r['id'] for r in rows];train=keys[:92];test=keys[92:]
refs=json.loads((source/'reference.json').read_text())
assert set(keys)==set(refs) and all(refs[k]['dataset']=='initial' for k in train)
paths={(a,r['id']):Path(r['path']) if a=='A0' else root/a/(r['id']+'.png') for r in rows for a in arms}

def norm(t):
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)

def write(name,data):
    with (root/(name+'.tsv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t');w.writeheader();w.writerows(data)

def load(m,a):
    p=source/f'{m}.json' if a=='A0' else root/f'{m}-{a}.json'
    data=json.loads(p.read_text());return {i:data[i]['text'] for i in keys}

texts={(m,a):load(m,a) for m in models for a in arms}
assert texts['C0','A0']=={k:v['text'] for k,v in json.loads((root/'C0-A0.json').read_text()).items()}
truth={k:norm(refs[k]['text']) for k in keys}
def errors(m,a,ids):return sum(lev.distance(truth[k],norm(texts[m,a][k])) for k in ids)
selection={}
for m in models:
    score={a:errors(m,a,train) for a in arms}
    selection[m]=dict(edits=score,chosen=min(arms,key=score.get))
lock=root/'selection.json'
if lock.exists():assert json.loads(lock.read_text())==selection
else:lock.write_text(json.dumps(selection,indent=2))
print(selection)
if '--select' in sys.argv:sys.exit()

metrics=[];details=[];dimensions=[]
for a in arms:
    for k in keys:
        img=cv2.imread(str(paths[a,k]),0);h,w=img.shape
        dimensions.append(dict(id=k,arm=a,height=h,width=w,ink=int((img<156).sum())))
for subset,ids in [('original',train),('validation',test),('combined',keys)]:
    for m in models:
        for a in arms:
            chars=sum(len(truth[k]) for k in ids);ed=errors(m,a,ids)
            delta=[errors(m,a,[k])-errors(m,'A0',[k]) for k in ids]
            word=sum(lev.distance(truth[k].split(),norm(texts[m,a][k]).split()) for k in ids)
            entry=dict(subset=subset,model=m,arm=a,chosen=selection[m]['chosen']==a,lines=len(ids),chars=chars,edits=ed,CER=round(ed*100/chars,3),word_edits=word,exact=sum(norm(texts[m,a][k])==truth[k] for k in ids),better=sum(d<0 for d in delta),worse=sum(d>0 for d in delta),caption_edits=errors(m,a,[k for k in ids if refs[k]['kind']=='cap']))
            metrics.append(entry)
            if subset=='validation' and entry['chosen']:print(entry)
for k in keys:
    for a in arms:
        row=dict(id=k,arm=a,**refs[k])
        for m in models:row.update({m:texts[m,a][k],m+'_edits':errors(m,a,[k])})
        details.append(row)
write('metrics',metrics);write('lines',details);write('dimensions',dimensions)
html=['''<!doctype html><meta charset=utf-8><title>Phase A · Line margins</title><style>body{font:16px system-ui;color:#173545;max-width:1100px;margin:auto;padding:2em}table{border-collapse:collapse;width:100%}td,th{padding:.5em;text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}b{color:#07735b}summary{padding:.5em;background:#eaf1f6;cursor:pointer;margin:3px}img{max-width:100%;border:1px solid #aaa}pre{white-space:pre-wrap;margin:.3em 0;font-size:16px}.bad{color:#953314}section{margin:1em 0}</style><h1>Phase A · Line margins</h1><p>Character edits, lower is better. Bold green marks the setting selected on the original 92 lines, with ties going to the first arm. The remaining 98 lines were not used for selection. The same references appeared in earlier experiments.</p><p>A1 and A2 use predicted masks, not human annotations. Padding is total added height before resize, split evenly above and below with equal pixel margins at left and right. For CNNs, split lines are padded piece by piece after binarization. Images show the whole crop before model-specific preprocessing.</p>''']
for s in ('original','validation','combined'):
    html.append('<h2>'+s.title()+'</h2><table><tr><th>Crop'+''.join('<th>'+v for v in models.values())+'</tr>')
    for a,n in zip(arms,names):
        html.append(f'<tr><td>{a} · {n}')
        for m in models:
            r=next(v for v in metrics if (v['subset'],v['arm'],v['model'])==(s,a,m));tag='b' if r['chosen'] else 'span'
            html.append(f"<td><{tag}>{r['edits']} · {r['CER']:.3f}%</{tag}>")
        html.append('</tr>')
    html.append('</table>')
html.append('<h2>Line review</h2><p>Open a row to compare the source and raw predictions. Brackets show normalized edit counts.</p>')
for k in keys:
    html.append(f'<details><summary>{escape(k)} · {escape(refs[k]["text"])}</summary>')
    for a,n in zip(arms,names):
        src=os.path.relpath(paths[a,k],root);html.append(f'<section><h4>{a} · {n}</h4><img loading=lazy src="{escape(src)}">')
        for m,label in models.items():
            e=errors(m,a,[k]);style='bad' if e else 'ok'
            html.append(f'<pre class="{style}">{label} [{e}]  {escape(texts[m,a][k])}</pre>')
        html.append('</section>')
    html.append('</details>')
(root/'comparison.html').write_text('\n'.join(html))
