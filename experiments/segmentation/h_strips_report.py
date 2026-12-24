"""Offline strip sweep report with scale and seam diagnostics."""
import csv
import json
from statistics import mean, median
from h_charts import STYLE, bars
from h_simple import OUT, ROOT, REF


def main():
    with (OUT/'strips.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    plan=json.loads((ROOT/'plan.json').read_text());refs=json.loads(REF.read_text())
    pages=sorted(refs)
    assert len(rows)==54 and len(pages)==3
    doc=['<!doctype html><meta charset=utf-8><title>Pattern geometry</title>',STYLE,
         '<style>table{width:100%;border-collapse:collapse;text-align:right}th,td{padding:7px;border-bottom:1px solid #ddd}tr:hover{background:#eee}</style>',
         '<a href="index.html">Simple recovery</a> · <a href="strips.tsv">Raw data</a><h1>Vertical strip width on sewing patterns</h1>',
         '<p>364 annotated rows on three development scans. Each method uses a full page and evenly spaced strips. Strip detections take priority. Matching requires distinct boxes with IoU ≥ 0.5. This is geometric recall, not OCR precision. Times sum cached and new segmentation passes, not end-to-end timings.</p>']
    for n in (2,3,4):
        chart=[];table=[]
        for pct in sorted({float(r['width']) for r in rows if int(r['n'])==n}):
            group=[r for r in rows if int(r['n'])==n and float(r['width'])==pct]
            assert [r['page'] for r in group]==pages
            a,b=[sum(int(r[k]) for r in group) for k in ('raw','matched')]
            seconds=mean(float(r['seconds']) for r in group)
            chart.append((f'{pct:g}% width',f'{seconds:.2f} s · {100*b/364:.1f}% matched',a,b))
            px=[round(plan[p]['size'][0]*pct/100) for p in pages]
            values=[f'{pct:g}%',f'{max(0,(n*pct-100)/(n-1)):.1f}%',f'{min(px)}–{max(px)}',*[r['matched'] for r in group],b]
            table.append('<tr>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>')
        doc.extend([f'<section><h2>{n} strips + full page</h2>',bars(chart,364,['Available before merging','After merging']),
                    '<table><tr><th>Width<th>Overlap¹<th>Strip px<th>1913 /56<th>020 /167<th>066 /141<th>Sum',*table,'</table></section>'])
    doc.append('<p>¹ Adjacent overlap as a percentage of sheet width. Strip pixels are rounded. The line network resizes every view to 2,000 pixels wide. Physical sheet width and type size matter: doubling scan DPI doubles both the sheet and the lettering in pixels.</p>')
    for p in pages:
        height=median(b[3]-b[1] for block in refs[p] for b in block.get('line_boxes',[]))
        doc.append(f'<p>{p}: {plan[p]["size"][0]:,} px wide, median annotated row band {height:g} px (not glyph height).</p>')
    (OUT/'strips.html').write_text(''.join(doc))


if __name__=='__main__':main()
