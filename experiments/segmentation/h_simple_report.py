"""Generate the visual recovery comparison after h_simple.py."""
import csv
from statistics import mean
from h_charts import bars, STYLE
from h_simple import OUT


def main():
    with (OUT/'results.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    ordinary=[r for r in rows if not int(r['pattern']) and not r['page'].endswith(('-154','-155'))]
    def total(items,key):return sum(int(r[key]) for r in items)
    assert len(ordinary)==35
    count=total(ordinary,'added')
    names={'simple':'Two strips','three':'Three strips','exact':'Exact quarters','narrow':'Four · 35%','quarters':'Four · 40%','wide':'Four · 45%'}
    chart=[]
    for k,name in names.items():
        a=[r for r in rows if r['pattern']=='1' and r['mode']==k]
        assert len(a)==3
        chart.append((name,'%.1f s / sheet'%mean(float(r['seconds']) for r in a),total(a,'raw'),total(a,'matched')))
    doc=f'''<!doctype html><meta charset=utf-8><title>Full page + vertical strips</title>{STYLE}
    <style>body{{font:16px/1.5 system-ui;padding:16px}}img{{width:100%}}</style>
    <a href="../summary.html">All H results</a> · <a href="results.tsv">Per-page data</a>
    <h1>Full page + vertical strips</h1>
    <section><small>ORDINARY PAGES · SIMPLE</small><h2>{total(ordinary,'matched')}/21 known omissions matched</h2>
    <p>Full page plus left and right 60% views. Kept all {total(ordinary,'base'):,} full-sheet boxes and added {count} candidates across 35 pages. Full sheet here is not the old landscape split. Both blank controls are separate. Window timings average {mean(float(r['seconds']) for r in ordinary):.2f} seconds, excluding recognition.</p>
    <p class="call">Not all new boxes are text. Embroidery, ruled borders and other repetitive marks still trigger detections. Inspect the contact sheets below. Known omissions were selected during development and are not an independent recall estimate.</p></section>
    <section><small>SEWING PATTERNS · THREE SHEETS</small><h2>More overlap helps at the seams</h2>
    <p>All variants also include the full page. Matched boxes use one-to-one IoU ≥ 0.5 on 364 marked rows. The full sheet alone matches 114. Dark bars show what survives seam rejection, filtering and deduplication, with strips taking priority.</p>
    {bars(chart,364,['All candidate boxes','After merging'])}
    <p>Four 40% strips start at 0%, 20%, 40% and 60%. The 35% variant keeps one more match overall, but 40% is faster here and keeps more rows on sheet 066. Timings are summed window measurements, not isolated end-to-end benchmarks.</p></section>
    <details><summary>Inspect additional ordinary-page boxes · source crops before deskew</summary>'''
    doc+=''.join(f'<img loading="lazy" alt="Candidate sheet {i+1}" src="additions-{i}.jpg">' for i in range((count+39)//40))
    (OUT/'index.html').write_text(doc+'</details>')


if __name__=='__main__':main()
