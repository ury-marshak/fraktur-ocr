"""Experiment C scoring, paired diagnostics, and offline review of line disagreements."""
from collections import Counter
from pathlib import Path
from statistics import mean
from html import escape
import csv,json,math,re,sys,unicodedata
from rapidfuzz.distance import Levenshtein as lev

out=Path('tmp/expC')
names={'C0':'German Print MLX','C1':'Digitue Kraken','C2':'Eynollah Fraktur 20250805','C3':'Eynollah general 20250930','C4':'Eynollah TrOCR 20250919'}
read=lambda key:json.loads((out/f'{key}.json').read_text())
manifest=read('manifest');refs=read('reference');prior=read('prior')
models=sys.argv[1:] or list(names)
outputs={k:read(k) for k in models}
allkeys=[r['id'] for r in manifest];keys=list(refs);pages={r['id']:r['page'] for r in manifest}
assert len(keys)==190 and set(keys)==set(allkeys[:190])
assert all(refs[i]['dataset']=='initial' for i in allkeys[:92])
for k,d in outputs.items():
    assert set(refs)<=d.keys()<=prior.keys(),k
    assert all(isinstance(v['text'],str) for v in d.values())
assert all(outputs['C0'][i]['text']==s for i,s in prior.items())


def norm(t):
    # Same as benchmark_resolution.norm, including original spelling and punctuation.
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)


def text(m,i):return outputs[m][i]['text']
def confidence(m,i):
    v=outputs[m][i].get('confidence')
    # Upstream CTCDecoder returns exp(-logp/steps), so smaller is better.
    if m in ('C2','C3') and v:return 1/v
    return v if isinstance(v,(int,float)) and math.isfinite(v) else None

def nums(s):return re.findall(r'\d+(?:[.,]\d+)?|\b[IVXLCDM]+\b|[¼½¾]',s)
def punct(s):return ''.join(c for c in s if unicodedata.category(c).startswith('P'))
def letters(s):return ''.join(c for c in s if c.isalpha())
def save(name,records):
    with (out/f'{name}.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0],delimiter='\t');w.writeheader();w.writerows(records)

truth={i:norm(row['text']) for i,row in refs.items()}
err={m:{i:lev.distance(truth[i],norm(text(m,i))) for i in keys} for m in models}
scored=[];summary=[]
for i in keys:
    row=dict(id=i,page=pages[i],**refs[i])
    for m in models:row.update({m:text(m,i),m+'_edits':err[m][i],m+'_confidence':confidence(m,i)})
    scored.append(row)
save('reference_scores',scored)
subsets={'combined':keys,'initial':keys[:92],'heldout':keys[92:]}
for kind in ('body','cap'):subsets['heldout_'+kind]=[i for i in keys[92:] if refs[i]['kind']==kind]
for page in sorted(set(pages.values())):subsets['page_'+page]=[i for i in keys if pages[i]==page]
for name,ids in subsets.items():
    for m in models:
        a=[truth[i] for i in ids];b=[norm(text(m,i)) for i in ids]
        def edits(fn):return sum(lev.distance(fn(x),fn(y)) for x,y in zip(a,b))
        def length(fn):return sum(len(fn(x)) for x in a)
        ce=sum(err[m][i] for i in ids);we=edits(str.split);nc=sum(map(len,a));nw=length(str.split)
        valid=[i for i in ids if confidence(m,i) is not None]
        low=sorted(valid,key=lambda i:confidence(m,i))[:math.ceil(len(valid)*.2)]
        row=dict(subset=name,model=m,lines=len(ids),chars=nc,edits=ce,CER=round(100*ce/nc,3),words=nw,word_edits=we,WER=round(100*we/nw,3),exact=sum(x==y for x,y in zip(a,b)),letters=length(letters),letter_edits=edits(letters),punctuation=length(punct),punct_edits=edits(punct),numbers=length(nums),number_edits=edits(nums),long_s=sum(text(m,i).count('ſ') for i in ids),mean_confidence=round(mean(confidence(m,i) for i in valid),5) if valid else None,low_quintile_edits=sum(err[m][i] for i in low) if valid else None)
        summary.append(row)
        if name in ('combined','initial','heldout'):print(name,m,nc,ce,row['CER'],row['WER'],row['exact'],row['letter_edits'],row['punct_edits'],row['number_edits'],row['long_s'],row['mean_confidence'],row['low_quintile_edits'])
save('metrics',summary)
common=[i for i in allkeys[92:] if all(i in d for d in outputs.values())]
diffs=[]
for i in common:
    vals=[norm(text(m,i)) for m in models];freq=Counter(vals);top=freq.most_common(1)[0]
    if len(freq)==1:continue
    diffs.append(dict(id=i,checked=i in refs,distinct=len(freq),votes_other=top[1] if vals[0]!=top[0] else 0,**{m:text(m,i) for m in models}))
diffs.sort(key=lambda r:(-r['votes_other'],r['id']));print('B3 shared',len(common),'disagreements',len(diffs))
if diffs:save('disagreements',diffs)
pairs=[]
for m in models[1:]:
    for label in ('combined','heldout'):
        ids=subsets[label];deltas=[err[m][i]-err['C0'][i] for i in ids]
        pair=dict(model=m,subset=label,better=sum(d<0 for d in deltas),worse=sum(d>0 for d in deltas),same=sum(d==0 for d in deltas),oracle=sum(min(err[m][i],err['C0'][i]) for i in ids),b3_disagreements=sum(norm(text(m,i))!=norm(text('C0',i)) for i in common))
        pairs.append(pair);print(pair)
if pairs:save('pairs',pairs)
for label in ('combined','heldout'):
    ids=subsets[label];print(label,'oracle',sum(min(err[m][i] for m in models) for i in ids),'all wrong',sum(all(err[m][i] for m in models) for i in ids))

votes=[]
for label in ('combined','initial','heldout'):
    for i in subsets[label]:
        readings=[norm(text(m,i)) for m in models]
        best,count=Counter(readings).most_common(1)[0]
        chosen=best if count>len(models)/2 else readings[0]
        votes.append(dict(subset=label,id=i,change=chosen!=readings[0],baseline=err['C0'][i],majority=lev.distance(truth[i],chosen),oracle=min(err[m][i] for m in models)))
    group=[v for v in votes if v['subset']==label]
    print(label,'majority:',{k:sum(v[k] for v in group) for k in ('change','baseline','majority','oracle')})
save('votes',votes)

html=['''<!doctype html><meta charset=utf-8><title>Experiment C · text recognition</title><style>body{max-width:1150px;margin:auto;font:16px system-ui;color:#182f40;padding:1em}td,th{padding:.4em;text-align:right;border-bottom:1px solid #ccc}td:first-child{text-align:left}summary{padding:.5em;background:#eef4f8;margin:3px 0;cursor:pointer}img{max-width:100%;margin-top:.6em}pre{white-space:pre-wrap;font-size:16px}small{color:#52677a}mark{background:#ffdfb2}button{padding:.4em}details{padding:.2em}</style><h1>Experiment C · fixed line images</h1><p>First set: 92 lines. New issues: 98 lines. Scores are per line; words split on whitespace. Long s, historical double hyphens and spacing before fractions are normalized. Raw readings are shown below. Confidence is model-specific, not comparable across engines.</p>''']
html.append('<p>For CNN-RNN, confidence here is the reciprocal of the raw Eynollah score (lower raw scores are better). Numeric tokens include digits, Roman numerals and fractions. Open a line to see its source and readings. Reference counts are edits in C0–C4 order.</p>')
for label in ('combined','heldout','initial','heldout_body','heldout_cap'):
    html.append(f'<h3>{label}</h3><table><tr><th>Model<th>Edits<th>CER %<th>WER %<th>Exact<th>Letters edited<th>Punct. edits<th>Numeric token edits</tr>')
    for r in summary:
        if r['subset']!=label:continue
        html.append('<tr>'+''.join(f'<td>{v}' for v in [names[r['model']],r['edits'],r['CER'],r['WER'],f"{r['exact']}/{r['lines']}",r['letter_edits'],r['punct_edits'],r['number_edits']])+'</tr>')
    html.append('</table>')
paths={r['id']:r['path'] for r in manifest}
for label,ids in [('Reference lines',keys),('Other B3 disagreements (unscored)',[r['id'] for r in diffs if not r['checked']])]:
    html.append(f'<h2>{label} · {len(ids)}</h2>')
    for i in ids:
        counts=' / '.join(str(err[m][i]) for m in models)+' edits' if i in refs else 'not transcribed'
        src=Path(paths[i]).relative_to('tmp');html.append(f'<details><summary>{escape(i)} · {counts}</summary><img loading=lazy src="../{src}">')
        if i in refs:html.append('<pre>Reference: '+escape(refs[i]['text'])+'</pre>')
        for m in models:
            v=confidence(m,i);extra=f' · confidence {v:.4g}' if v is not None else ''
            tag='mark' if i in refs and err[m][i] else 'b'
            html.append(f'<pre><{tag}>{m}</{tag}> <small>{names[m]}{extra}</small>\n{escape(text(m,i))}</pre>')
        html.append('</details>')
(out/'comparison.html').write_text('\n'.join(html))
