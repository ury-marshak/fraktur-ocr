"""Score the 12 paired-input arms, locking choice before disclosing validation."""
from margin_run import rows,source,Path,json,cv2,np
from rapidfuzz.distance import Levenshtein as lev
from html import escape
import re,csv,sys,os

root=Path('tmp/binphase');refs=json.loads((source/'reference.json').read_text())
keys=[r['id'] for r in rows];train=keys[:92];test=keys[92:]
assert set(keys)==set(refs) and all(refs[k]['dataset']=='initial' for k in train)
labels=['Enhanced + Otsu','Enhanced twice','Enhanced + neural','Original + neural','Original twice','Neural twice']

def norm(t):
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)

def save(name,records):
    with (root/f'{name}.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t');w.writeheader();w.writerows(records)

def load(path):
    d=json.loads(path.read_text());return {k:d[k]['text'] for k in keys}

texts={'B0-0':load(source/'C3.json'),'B0-10':load(Path('tmp/margins/C3-A3.json'))}
for a in range(1,6):
    for p in (0,10):
        label=f'B{a}-{p}';texts[label]=load(root/f'{label}.json')
texts['GP']=load(source/'C0.json')
truth={k:norm(refs[k]['text']) for k in keys}
def err(label,k):return lev.distance(truth[k],norm(texts[label][k]))
initial={label:sum(err(label,k) for k in train) for label in texts if label!='GP'}
choice=min(initial,key=initial.get);selection=dict(initial=initial,chosen=choice)
lock=root/'selection.json'
if lock.exists():assert json.loads(lock.read_text())==selection
else:lock.write_text(json.dumps(selection,indent=2))
print(selection)
if '--select' in sys.argv:sys.exit()
metrics=[];detail=[]
for subset,ids in [('initial',train),('validation',test),('combined',keys)]:
    for label in texts:
        baseline='B0-10' if label.endswith('-10') else 'B0-0'
        nums=lambda s:re.findall(r'\d+(?:[.,]\d+)?|\b[IVXLCDM]+\b|[¼½¾]',s)
        def edits(fn):return sum(lev.distance(fn(truth[k]),fn(norm(texts[label][k]))) for k in ids)
        e=sum(err(label,k) for k in ids);nc=sum(len(truth[k]) for k in ids);we=edits(str.split);nw=sum(len(truth[k].split()) for k in ids)
        delta=[err(label,k)-err(baseline,k) for k in ids]
        r=dict(subset=subset,arm=label,chars=nc,edits=e,CER=round(100*e/nc,3),words=nw,word_edits=we,WER=round(100*we/nw,3),exact=sum(not err(label,k) for k in ids),better=sum(d<0 for d in delta),worse=sum(d>0 for d in delta),numeric_edits=edits(nums),caption_edits=sum(err(label,k) for k in ids if refs[k]['kind']=='cap'),oracle_with_GP=sum(min(err(label,k),err('GP',k)) for k in ids))
        metrics.append(r)
        if subset=='combined' or label==choice:print(r)
save('metrics',metrics)
for k in keys:
    r=dict(id=k,**refs[k]);
    for label in texts:r.update({label:texts[label][k],label+'_edits':err(label,k)})
    detail.append(r)
save('lines',detail)
html=['''<!doctype html><meta charset=utf-8><title>Phase B · Eynollah input pairs</title><style>body{font:16px system-ui;color:#1b3647;max-width:1150px;margin:auto;padding:1em}table{width:100%;border-collapse:collapse}td,th{padding:.4em;text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}summary{background:#e6f1f5;padding:.55em;margin:3px;cursor:pointer}img{max-width:100%;border:1px solid #eee}pre{white-space:pre-wrap;margin:.3em 0;font-size:16px}.bad{color:#983116}.chosen{background:#def5dc}small{display:block}</style><h1>Phase B · Eynollah general</h1><p>Each cell shows character edits / CER. Green marks the pair and padding chosen on the initial 92 lines. The other 98 appeared in earlier experiments but did not select this setting. Neural input comes from Eynollah 20210425 on the original grayscale page. Repeated inputs isolate one source. B0 and German Print are frozen controls.</p><table><tr><th>Pair · added height<th>Initial 92<th>Validation 98<th>All 190<th>Perfect lines</tr>''']
for label in texts:
    name='German Print MLX' if label=='GP' else f'{label[:2]} {labels[int(label[1])]} · {label[3:]}%'
    group=[r for r in metrics if r['arm']==label]
    html.append(f'<tr class="{"chosen" if label==choice else ""}"><td>{name}'+''.join(f"<td>{r['edits']} / {r['CER']:.3f}%" for r in group)+f"<td>{group[-1]['exact']}</tr>")
html.append('</table><h2>Line review</h2><p>Images before padding and model resize. Brackets show normalized edits. Rows with the largest change from the unpadded B0 control appear first.</p>')
(root/'otsu').mkdir(exist_ok=True)
for r in sorted(rows,key=lambda r:-abs(err('B0-0',r['id'])-err(choice,r['id']))):
    k=r['id'];html.append(f'<details><summary>{k} · {escape(refs[k]["text"])}</summary>')
    otsu=cv2.threshold(cv2.imread(r['path'],0),0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1]
    assert cv2.imwrite(str(root/'otsu'/f'{k}.png'),otsu)
    for name,path in [('Original',root/'raw'/f'{k}.png'),('Enhanced',Path(r['path'])),('Otsu',root/'otsu'/f'{k}.png'),('Neural',root/'neural'/f'{k}.png')]:
        assert path.exists();html.append(f'<small>{name}</small><img loading=lazy src="{os.path.relpath(path,root)}">')
    for label in texts:
        e=err(label,k);style='bad' if e else 'ok';html.append(f'<pre class="{style}">{label} [{e}]  {escape(texts[label][k])}</pre>')
    html.append('</details>')
(root/'comparison.html').write_text('\n'.join(html))
