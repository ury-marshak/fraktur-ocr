"""Score all detections in each region in reading order, including extras."""
import csv,json
from html import escape
from heldout_regions import boxes,out
from benchmark_resolution import norm,Levenshtein

refs={(int(y),k):s.split('|') for y,k,s in csv.reader(open('heldout-reference.tsv'),delimiter='\t')}
data={y:json.loads((out/str(y)/'ocr.json').read_text()) for y in boxes}
methods=list(next(iter(data.values())))
assert len(refs)==24 and all(list(d)==methods for d in data.values())
rows=[];body=[]
for (year,kind),lines in refs.items():
    ref=norm(' '.join(lines))
    body.append(f'<h2 id="{year}-{kind}">{year} · {kind}</h2><img src="{year}/{kind}.png" alt="{year} {kind}"><p><b>Manual reference</b></p><pre>{escape(chr(10).join(lines))}</pre>')
    for method in methods:
        preds=data[year][method][kind]
        texts=[r['text'] for r in preds]
        s=norm(' '.join(texts));dist=Levenshtein.distance(ref,s)
        rows.append(dict(year=year,kind=kind,method=method,chars=len(ref),edits=dist,expected=len(lines),detected=len(texts),reference=ref,text=s))
        body.append(f'<details><summary>{method}: {dist} edits · {len(texts)}/{len(lines)} lines</summary><pre>{escape(chr(10).join(texts))}</pre></details>')
with (out/'scores.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');w.writeheader();w.writerows(rows)
html=['''<!DOCTYPE html><meta charset=utf-8><title>Held-out line segmentation</title><style>body{max-width:1100px;font:16px system-ui;margin:auto;padding:2em;color:#172631}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.4em;text-align:right}pre{white-space:pre-wrap;font-size:16px}img{max-width:100%}summary{padding:.3em;cursor:pointer}h2{border-top:1px solid #bbb;padding-top:1em}</style><h1>12 new issues · fixed-region OCR</h1><p>One body sample and one caption per page. Whole-block Levenshtein after joining lines with spaces and applying the same text normalization to both sides. All detected lines count. Manual readings are provisional. Hybrid uses guarded components for body, joined neural lines for captions; confidence compares mean character peaks only for one-to-one matches across a block. Click a year to inspect scans and readings.</p><table><tr><th>Method<th>Body edits<th>Caption edits<th>All edits<th>CER<th>Lines<th>Wrong-count blocks<th>Median block CER</tr>''']
from statistics import median
for m in methods:
    a=[r for r in rows if r['method']==m];n=sum(r['chars'] for r in a);e=sum(r['edits'] for r in a)
    vals=[m,*[sum(r['edits'] for r in a if r['kind']==k) for k in ['body','cap']],e,f'{100*e/n:.2f}%',sum(r['detected'] for r in a),sum(r['expected']!=r['detected'] for r in a),f"{100*median(r['edits']/r['chars'] for r in a):.2f}%"]
    print(*vals);html.append('<tr>'+''.join(f'<td>{v}' for v in vals)+'</tr>')
print(n,sum(r['expected'] for r in a));html.append(f'</table><p>{n} characters, {sum(r["expected"] for r in a)} reference lines.</p><table><tr><th>Sample'+''.join(f'<th>{m}' for m in methods)+'</tr>')
for year,k in refs:
    vals=[r['edits'] for r in rows if r['year']==year and r['kind']==k];print(year,k,*vals)
    html.append(f'<tr><td><a href="#{year}-{k}">{year} {k}</a>'+''.join(f'<td>{v}' for v in vals)+'</tr>')
(out/'comparison.html').write_text('\n'.join(html+['</table>']+body))
