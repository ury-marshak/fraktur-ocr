"""Create a local review page for Experiment A, including unmatched detections."""
from html import escape as esc
from pathlib import Path
import json
from benchmark_resolution import norm

out=Path('tmp/lines')
methods=['projection','deskew','ocropus','ccomps','eynollah','joined','guarded']
pages=[6,1,2]
data={(m,p):json.loads((out/f'{m}-{p}/results.json').read_text()) for m in methods for p in pages}
html=['''<!doctype html><meta charset=utf-8><title>Line segmentation • Experiment A</title>
<style>body{max-width:1100px;margin:2em auto;padding:0 1em;font:16px system-ui;color:#182639}table{border-collapse:collapse}td,th{padding:.5em;border:1px solid #ddd;text-align:right}td:first-child{text-align:left}summary{cursor:pointer;padding:.55em;background:#eef3fa;margin:.3em 0}figure{margin:.75em 0;padding:.5em;border-left:4px solid #198777}.bad{border-color:#c64b38}img{display:block;max-width:100%;margin:.5em 0}code{white-space:pre-wrap}h2{margin-top:2em}</style>
<h1>Experiment A · fixed text regions</h1><p>German Print FP16, 120 px. Character edits on 92 checked lines only. Missing samples count as deletions. Extra detections are listed separately, not scored. Matched is relative to projection, not ground truth.</p>
<table><tr><th>Method<th>Page 06 body<th>Page 06 captions<th>ANNO 1<th>ANNO 2<th>Edits<th>CER<th>Matched<th>Extra<th>Missing samples</tr>''']
for m in methods:
    stats=[data[m,p]['summary'] for p in pages]
    refs=[r for p in pages for r in data[m,p]['rows'] if r['ref'] is not None]
    chars=sum(len(norm(r['ref'])) for r in refs)
    assert (len(refs),chars)==(92,4019)
    total=sum(s['edits'] for s in stats);caps=stats[0]['caption_edits']
    vals=[m,stats[0]['edits']-caps,caps,stats[1]['edits'],stats[2]['edits'],total,f'{100*total/chars:.2f}%',sum(s['matched'] for s in stats),sum(s['extra'] for s in stats),sum(s['missing_refs'] for s in stats)]
    print(*vals);html.append('<tr>'+''.join(f'<td>{v}' for v in vals)+'</tr>')
html.append('</table><p>Open any row to compare the actual crops and OCR. Red indicates a difference from the normalized reference.</p>')
for p in pages:
    html.append(f'<h2>{"Page 06" if p==6 else "ANNO "+str(p)}</h2>')
    for i,base in enumerate(data['projection',p]['rows']):
        if base['ref'] is None: continue
        k=base['id'];rows=[data[m,p]['rows'][i] for m in methods]
        assert all(r['id']==k and r['ref']==base['ref'] for r in rows)
        counts=' / '.join(str(r['edits']) for r in rows)
        html.append(f'<details {"open" if k=="cap76_2" else ""}><summary>{esc(k)} · {counts} edits</summary>Reference: {esc(base["ref"])}')
        for m,r in zip(methods,rows):
            crop=f'<img loading=lazy src="{m}-{p}/{esc(k)}.png" alt="{m} crop">' if r['matched'] is not None else ' — unmatched — '
            html.append(f'<figure class="{"bad" if r["edits"] else "ok"}"><b>{m} · {r["edits"]}</b>{crop}<code>{esc(r["text"])}</code></figure>')
        html.append('</details>')
    for m in methods:
        d=data[m,p];used={r['matched'] for r in d['rows']};other=[r for j,r in enumerate(d['detections']) if j not in used]
        lost=[r for r in d['rows'] if r['matched'] is None]
        if not (other or lost):continue
        html.append(f'<details><summary>{m}: {len(lost)} unmatched baseline lines, {len(other)} extra detections</summary>')
        for r in lost+other:
            text=data['projection',p]['rows'][d['rows'].index(r)]['text'] if 'matched' in r else r['text']
            html.append(f'<p>{"Missing" if "matched" in r else "Extra"} · {esc(r["id"])}: {esc(text)}</p>')
        html.append('</details>')
(out/'comparison.html').write_text('\n'.join(html))
