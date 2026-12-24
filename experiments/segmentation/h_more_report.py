"""Score the extension separately and together with the original three sheets."""
import csv
import json
from statistics import mean
import cv2
from h_more import OUT,WIDTHS,axis
from h_simple import OUT as PREVIOUS, lines, align, merge
from h_charts import STYLE,bars


def score(page,info,refs):
    w,h=info['size'];data=json.loads((OUT/(page+'.json')).read_text())
    gray=cv2.imread(str(OUT/(page+'-levels.png')),0)
    assert gray.shape==(h,w) and len(data)==40
    base=data[f'0-{w}'];rows=[]
    for n,widths in {1:[100],**WIDTHS}.items():
        for pct in widths:
            views=[(x,r,data[f'{x}-{r}']) for x,r in axis(w,n,pct/100)] if n>1 else []
            merged=merge(lines(base),[(x,r,lines(v)) for x,r,v in views],w,gray=gray,prefer_strips=True) if views else lines(base)
            matched=align(refs,[dict(kind='line',box=b) for _,b,*_ in merged])
            raw=align(refs,[d for v in [base,*[v for _,_,v in views]] for d in v['detections']])
            assert set(range(len(refs)))>=set(matched) and len(matched)<=len(raw)
            rows.append(dict(page=page,n=n,width=round(pct,3),targets=len(refs),raw=len(raw),matched=len(matched),output=len(merged),seconds=round(base['seconds']+sum(v['seconds'] for _,_,v in views),3)))
    return rows


def main():
    pages=json.loads((OUT/'pages.json').read_text());refs=json.loads((OUT/'refs.json').read_text())
    rows=[r for page,p in pages.items() for r in score(page,p,refs[page])]
    assert len(rows)==76
    with (OUT/'results.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
    with (PREVIOUS/'strips.tsv').open() as f:old=list(csv.DictReader(f,delimiter='\t'))
    total=sum(map(len,refs.values()));combined=total+364
    doc=['<!doctype html><meta charset=utf-8><title>Sewing patterns · extended sweep</title>',STYLE,
        '<style>table{width:100%;border-collapse:collapse;text-align:right}th,td{padding:6px;border-bottom:1px solid #ddd}tr:hover{background:#eee}</style>',
        '<a href="../simple/strips.html">Original sweep</a> · <a href="results.tsv">New measurements</a> · <a href="landscape.tsv">Landscape inventory</a>',
        '<h1>Four additional sewing patterns</h1>',
        f'<p>{total} selected prose rows on four new scans, plus 364 existing reference rows. Each strip configuration uses the full page as fallback. Matches are one-to-one at IoU ≥ 0.5. No OCR, false-positive penalty or claim of whole-sheet accuracy. Times for new scans include window segmentation and crop extraction, not enhancement or recognition.</p>',
        '<section><small>REFERENCE OVERLAYS · SELECTED ROWS, NOT ENTIRE SHEETS</small>']
    for page,p in pages.items():
        doc.append(f'<p><a href="{page}-refs.jpg">{page}</a> · {p["size"][0]} × {p["size"][1]} · {len(refs[page])} rows</p>')
    doc.append('</section><section><h2>Matches by sheet</h2><div style="overflow:auto"><table><tr><th>Views<th>1913<th>1897<th>1898<th>1919<th>New<th>Old<th>All<th>New time</tr>')
    chart=[]
    for n,widths in {1:[100],**WIDTHS}.items():
        for pct in widths:
            def group(data):return [r for r in data if int(r['n'])==n and float(r['width'])==round(pct,3)]
            a=group(rows);b=group(old);hits=[r['matched'] for r in a];count=sum(hits);before=sum(int(r['matched']) for r in b) if n>1 else 114
            assert len(a)==4 and (n==1 or len(b)==3)
            t=mean(r['seconds'] for r in a);label=f'{n} × {pct:g}%' if n>1 else 'Full'
            cells=[label,*hits,count,before,count+before,f'{t:.2f}s']
            print(*cells,round(100*mean([r['matched']/r['targets'] for r in a]+[int(r['matched'])/int(r['targets']) for r in b]),2))
            doc.append('<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>')
            chart.append((label,f'{count+before}/{combined} combined',100*before/364,100*count/total))
    doc.extend(['</table></div></section><section><h2>Matched share of annotated rows</h2>',bars(chart,100,['Original three sheets','Four additional sheets'],True),'</section>'])
    (OUT/'index.html').write_text(''.join(doc))


if __name__=='__main__':main()
