"""Join H outputs after the full sweep. Counts are not extrapolated to whole-page recall."""
import csv
from html import escape
from collections import Counter
from pathlib import Path
from h_run import ROOT, PATTERNS, MODELS
from h_metrics import WINDOWS


def read(name):
    with (ROOT/(name+'.tsv')).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def table(columns,rows):
    return '<table><thead><tr>'+''.join(f'<th>{escape(c)}</th>' for c in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(c))}</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table>'


def pct(x):return f'{float(x):.2%}' if x!='' else '—'


def patterns():
    per={(r['page'],r['arm']):int(r['matched']) for r in read('patterns') if r['model']=='eynollah'}
    bottom=Counter()
    for r in read('pattern_lines'):
        if r['model']=='eynollah' and r['block'].startswith(('066-skirt-','066-blouse-','066-dress-')) and r['match']:
            bottom[r['arm']]+=int(r['match'])
    rows=[]
    for arm in [*WINDOWS,'H3b','H3h','H3i5','H3i50','H3i100']:
        scores=[per[p,arm] for p in PATTERNS]
        rows.append([arm,*scores,sum(scores),bottom[arm]])
    return '<h2>Pattern sheets · Eynollah line matches</h2><p>One-to-one IoU ≥0.5 against approximate typographic bands. Overlapping windows provide multiple chances; false positives and duplicates are not penalized here. H3b splits in half; H3h sees only the bottom 22%; H3i supplies the true block location and is diagnostic only. H3a/c/d/e/f/g correspond to H1a/H2a2/H2a3/H1d/H2c32/H1i.</p>'+table(['Arm','066 /141','020 /167','1913 /56','Total /364','066 bottom prose /54'],rows)+'''<p>On 066 the two halves match 27/54 bottom rows. Four regions in columns 4–5 had strong support but median heights of 14.5–15.5, below the hatching cutoff of 16. They account for 22 omitted lines. The remaining five unmatched lines cannot all be attributed to this filter. H2a3 matches 54/54. <a href="filter.tsv">Filter decisions</a> · <a href="pattern_stages.tsv">Mask trace</a></p>'''


def main():
    audit=read('audit');metrics=read('metrics');ocr=read('ocr/metrics');g=read('g_recovery')
    import sys
    complete=len(audit)==240 and not any(int(r['missing']) for r in audit) and all(int(r['pages'])==40 for r in metrics)
    assert complete or '--preview' in sys.argv
    pending={m for m in MODELS if any(int(r['pages'])!=40 for r in metrics if r['model']==m) or any(int(r['missing']) for r in audit if r['model']==m)}
    assert len(ocr)==1+4*len(WINDOWS) and all(r['status']=='complete' and int(r['expected'])==98 for r in ocr)
    count=sum(int(r['present']) for r in audit)
    doc=['''<!doctype html><meta charset=utf-8><title>H · Development results</title><style>body{max-width:1150px;margin:4% auto;padding:0 18px;color:#183344;font:16px/1.5 system-ui}th,td{text-align:right;padding:5px 10px;border-bottom:1px solid #ccd}th{background:#e3eeee;position:sticky;top:0}tr:hover{background:#faf3db}a{color:#00667c}h2{margin-top:2em}</style><h1>H · Development results</h1><p><a href="index.html">Compare scans</a> · <a href="metrics.html">Heatmaps</a> · <a href="patterns.html">Patterns</a> · <a href="retention.html">Line retention</a> · <a href="ocr/analysis.md">OCR</a> · <a href="complement.tsv">Pairs</a> · <a href="pilot.tsv">Pilot</a> · <a href="audit.tsv">Audit</a></p>''',f'<p>40 development scans · six models · {count:,} / 22,020 unique model/window evaluations · {240*len(WINDOWS):,} planned H1/H2 cells. The 20 validation scans were excluded. Results are exploratory, not estimates of corpus-wide accuracy.</p>']
    if not complete:
        doc.append('<p><strong>Interim snapshot.</strong> Pending: '+', '.join(sorted(pending))+'. Dashes are pending, not zero. Pattern and sampled OCR tests are complete.</p>')
    from h_charts import overview
    doc.extend([overview(read,metrics,ocr,pending),'<details><summary>Detailed results · tables, methods and sources</summary>'])
    doc.append('''<h2>What changes the decision?</h2>
    <p><b>Keep the line detector fixed when comparing regions.</b> Heron on two overlapping horizontal bands (H2b2) covers 18 of 21 known omissions and preserves all 98 sampled lines with 25 character edits, matching B3. Its shifted grid (H2e) raises mean text coverage from 89.1% to 98.0% but costs more. Neither result establishes full-page recall.</p>
    <p><b>Check line integrity alongside CER.</b> DocStructBench H1g has 22 edits versus 25 for B3, but splits two lines. Its full-page version misses nine lines. Selecting the lowest edit count from 76 configurations on the same small sample overstates the evidence for replacement.</p>
    <p><b>Do not subtract artwork from text.</b> Heron full-sheet pictures hit 148/148 illustration patches, but also cover 34.4% of sampled text area averaged over pages. The historical specialist reaches only 58.8% mean illustration coverage at its best tested geometry. Picture boxes are context, not exclusion masks.</p>
    <p><b>Treat pattern sheets separately.</b> The 40% 3×3 grid covers 363/364 annotated rows with Eynollah text regions, versus 237 full-sheet. See one-to-one line matches below: a region alone is not a readable line.</p>''')
    doc.append(patterns())
    for layer in ('text','picture'):
        rows=[]
        for model in MODELS:
            items=[r for r in metrics if r['model']==model and r['layer']==layer]
            if model in pending:
                if items:rows.append([model,'pending',*['—']*6])
                continue
            if not items:continue
            best=max(items,key=lambda r:float(r[layer+'_macro']))
            for r in items:
                if r['arm']=='H1a' or r==best:
                    rows.append([model,r['arm'],pct(r[layer+'_macro']),f"{r['hits']}/{r['patches']}",pct(r['picture_macro' if layer=='text' else 'text_macro']),pct(r['paper_macro']),pct(r['blank_macro']),round(float(r['seconds_per_page']),2)])
        doc+=['<h2>'+layer.title()+' · full sheet and highest mean coverage per model</h2><p>Mean across annotated pages, union of window masks. Hit = ≥80% of a patch. Off-target coverage is a warning, not a measured false-positive rate. These selections optimize coverage only. Seconds sum recorded window timings under concurrent load; Eynollah also ran line extraction.</p>',table(['Model','Arm','Coverage','Hits','Other class','Paper','Blanks','s/page'],rows)]
    pairs=[r for r in read('complement') if r['layer']=='text' and 'eynollah' in (r['model_a'],r['model_b']) and (r['arm_a'] if r['model_a']=='eynollah' else r['arm_b'])=='H1a']
    rows=[]
    for model in ('heron','ds','dl','v8'):
        if not complete:
            rows.append([model,*['—']*6]);continue
        r=max((r for r in pairs if model in (r['model_a'],r['model_b'])),key=lambda r:float(r['text_macro']))
        i='a' if r['model_a']=='eynollah' else 'b';j='b' if i=='a' else 'a'
        rows.append([model,r['arm_'+j],r[i+'_hits'],r['union_hits'],pct(r['text_macro']),pct(r['picture_macro']),pct(r['paper_macro'])])
    doc+=['<h2>Supplementing full-sheet Eynollah</h2><p>Best union by mean text coverage per partner. Full sheet is not the deployed split on 066 and 221.</p>',table(['Partner','Arm','EY hits','Union hits','Text','Picture','Paper'],rows)]
    rows=[]
    for arm in WINDOWS:
        line=[r for r in g if r['arm']==arm and r['layer']=='line']
        if complete:assert len(line)==24
        hits=[sum(int(r['hit']) for r in g if r['arm']==arm and r['model']==m and r['layer']=='text' and r['lettering']=='1') if m not in pending else '—' for m in ('eynollah','ds','dl','heron','v8')]
        boxes=sum(float(r['best_line_iou'])>=.5 for r in line if r['lettering']=='1')
        controls=sum(int(r['hit']) for r in line if r['lettering']=='0')
        rows.append([arm,*hits,*([boxes,controls] if complete else ['—','—'])])
    doc+=['<h2>Previously missed lettering</h2><p>21 locations selected by G’s overlapping windows, so H1c has a selection advantage. Text coverage ≥80% does not imply legibility. EY box = best line IoU ≥0.5. Controls count line coverage of dashes and a motif.</p>',table(['Arm','EY','DS','DL','Heron','v8','EY box','Controls /3'],rows)]
    rows=[]
    for model in ('eynollah','ds','dl','heron','v8'):
        items=[r for r in ocr if r['model']==model];best=min(int(r['edits']) for r in items)
        for r in items:
            if r['arm'] in ('H1a','B3','H2f') or int(r['edits'])==best:rows.append([model,r['arm'],r['intact'],r['missing'],r['fragmented'],r['merged'],r['edits'],pct(r['cer'])])
    doc+=['<h2>Region replacement · baseline, full page and lowest edit counts</h2><p>Fixed Eynollah line mask and German Print recognition, 98 checked lines, 4,995 characters. Not a test of tiled Eynollah line recognition. <a href="ocr/metrics.tsv">All 77 rows</a></p>',table(['Model','Arm','Intact','Missing','Split','Merged','Edits','CER'],rows)]
    doc.append('</details>')
    (ROOT/'summary.html').write_text(''.join(doc))


if __name__=='__main__':main()
