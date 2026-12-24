"""Offline visual overview for the H development report."""
from html import escape
from collections import Counter

NAMES={'eynollah':'Eynollah','heron':'Heron','ds':'DocLayout · DS','dl':'DocLayout · DL','v8':'YOLOv8s','historic':'Historic YOLO11'}
STYLE='''<style>
:root{--ink:#2d3142;--accent:#bf4520;--muted:#52647a}body{background:#f5f5f5;color:var(--ink);max-width:1050px;margin:32px auto 80px}h1{letter-spacing:-.04em;font-size:clamp(32px,5vw,54px);line-height:1.1;margin-bottom:16px}h2{line-height:1.18;letter-spacing:-.02em}section{background:white;padding:clamp(14px,3vw,34px);margin:20px 0;border:1px solid #ddd;border-radius:12px;break-inside:avoid}section h2{margin:6px 0 12px;font-size:clamp(23px,3vw,32px)}section p{max-width:80ch;margin:10px 0}small,summary{color:var(--accent);font-weight:700;letter-spacing:.06em}summary{cursor:pointer;padding:18px;background:white}details,figure{overflow:auto}figure{margin:18px 0 8px}svg{width:100%;display:block;min-width:590px;font:17px system-ui;fill:var(--ink);font-variant-numeric:tabular-nums}.legend{font-size:15px;color:var(--muted)}.sw{display:inline-block;width:12px;height:12px;background:var(--muted);border-radius:2px;margin:0 6px 0 12px}.sw:first-child{margin-left:0;background:#bac4d0}.call{border-left:4px solid var(--accent);padding-left:15px}.tiles{display:flex;flex-wrap:wrap;gap:14px;margin:24px 0}.tiles div{flex:1;min-width:130px;text-align:center;font-size:14px}.tiles svg{min-width:0;width:86px;margin:0 auto 8px}.tiles b{display:block}a{color:#334c69} @media print{body{margin:0}svg{min-width:0}section{padding:12px}details{display:none}}
</style>'''


def bars(rows, limit, labels, percent=False):
    """Paired lengths share a zero baseline. Text stays outside the plot."""
    fmt=lambda n: f'{n:.1f}%' if percent else str(n)
    h=64*len(rows)+40
    out=['<figure><p class="legend">'+''.join('<i class="sw"></i>'+escape(k) for k in labels)+'</p>',f'<svg viewBox="0 0 900 {h}" role="img"><title>{escape(" vs ".join(labels))}</title>']
    for i in range(5):
        x=202+i*126
        out.append(f'<path d="M{x} 28V{h-5}" stroke="#e0e4e7"/><text x="{x}" y="18" font-size="14" text-anchor="middle">{limit*i/4:g}{"%" if percent else ""}</text>')
    for j,(name,sub,a,b) in enumerate(rows):
        y=64*j+57
        out.append(f'<text x="0" y="{y}" font-weight="650">{escape(name)}</text><text x="0" y="{y+19}" font-size="14" fill="#52647a">{escape(sub)}</text>')
        if a is None:
            out.append(f'<text x="215" y="{y+5}">Pending</text>');continue
        for n,c,dy in ((a,'#bac4d0',-16),(b,'#52647a',3)):
            assert 0<=n<=limit
            out.append(f'<rect x="202" y="{y+dy}" width="{504*n/limit:.2f}" height="16" rx="2" fill="{c}"/>')
        out.append(f'<text x="890" y="{y+7}" text-anchor="end">{fmt(a)} → <tspan font-weight="700">{fmt(b)}</tspan></text>')
    return ''.join(out)+'</svg></figure>'


def tiles():
    out=['<div class="tiles">']
    for arm,label,starts,w in [('H2f','Cross · 60%',[0,40],60),('H1a','Full sheet',[0],100),('H2b2','Two bands',[0,40],60),('H2a3','Three strips',[0,30,60],40),('H1g','3 × 3 · 50%',[0,25,50],50),('H1i','3 × 3 · 40%',[0,30,60],40),('H2e','Shifted grid',[0,50],50)]:
        rects=[(x,y,100 if arm=='H2b2' else w,100 if arm=='H2a3' else w) for x in ([0] if arm=='H2b2' else starts) for y in ([0] if arm=='H2a3' else starts)]
        if arm=='H2f':rects=[(0,y,100,60) for y in starts]+[(x,0,60,100) for x in starts]
        out.append('<div><svg viewBox="-2 -2 104 104" aria-hidden="true">')
        for x,y,r,b in rects:out.append(f'<rect x="{x}" y="{y}" width="{r}" height="{b}" fill="#52647a" fill-opacity=".17" stroke="#52647a"/>')
        if arm=='H2e':out.append('<path d="M25 0V100M75 0V100M0 25H100M0 75H100" stroke="#bf4520" stroke-width="2" stroke-dasharray="5 3"/>')
        out.append(f'</svg><b>{arm}</b>{label}</div>')
    return ''.join(out)+'</div>'


def cross_report(read,metrics,ocr):
    idx={(r['model'],r['arm']):r for r in metrics if r['layer']=='text'}
    rows=[]
    for m,name in NAMES.items():
        if (m,'H2f') not in idx:continue
        rows.append((name,idx[m,'H2f']['hits']+' / 355 patches',*[100*float(idx[m,k]['text_macro']) for k in ('H1a','H2f')]))
    rec=[r for r in read('retention') if r['arm']=='H2f']
    totals=lambda k:sum(int(r[k]) for r in rec)
    hits=sum(float(r['best_line_iou'])>=.5 for r in read('g_recovery') if r['arm']=='H2f' and r['layer']=='line' and r['lettering']=='1')
    edits=', '.join(NAMES[r['model']]+' '+r['edits'] for r in sorted(ocr,key=lambda r:int(r['edits'])) if r['arm']=='H2f')
    return f'''<section id="cross"><small>H2f / CROSS SPLIT · FOUR WINDOWS</small><h2>Two orientations recover different lines</h2>
    <p>Top and bottom each span 60% of page height. Left and right each span 60% of page width. The bands overlap by 20 percentage points in each direction. This combines the existing H2b2 and H2a2 predictions, without rerunning identical windows.</p>
    {bars(rows,100,['Full page','Cross · mean text-patch coverage'],True)}
    <p class="call"><b>{hits}/21 known omissions matched · {totals('retained'):,}/{totals('baseline_lines'):,} baseline boxes retained.</b> Eynollah matched {totals('duplicate_support'):,} baseline boxes more than once. These are raw candidates, not deduplicated OCR. Recorded window time totals 9.46 s/page versus 2.09 s for the full sheet.</p>
    <p><b>Exception: patterns.</b> The cross matched 259/364 rows, below two halves (292) and the 40% grid (359). On sheet 066 alone it matched 126/141. Use the denser grid for patterns.</p>
    <p><b>OCR edits on 98 lines:</b> {edits}. Heron preserved all lines and tied the baseline (25). This replaces regions only; Eynollah line extraction stays fixed. It does not score a merged Eynollah cross transcript.</p>
    <p><a href="index.html">Inspect H2f on the scans</a> · <a href="retention.html">Retention by layout</a></p></section>'''


def overview(read,metrics,ocr,pending):
    doc=[STYLE,'''<section><small>01 / WHERE TO LOOK</small><h2>Keep the full page. Try a second view for missed text.</h2><p>Heron on two overlapping horizontal bands covered <b>18 of 21</b> previously missed locations, versus 11 on the full page. All 98 sampled OCR lines stayed intact. These are two separate tests: covering a location does not mean its words were read correctly.</p>''',tiles(),'<p class="legend">Each square represents a page. Darker areas show overlap. Dashed lines show the second grid, clipped at the edges.</p></section>']
    if not pending:
        doc.append(cross_report(read,metrics,ocr))
        pairs={r['arm_a']:r for r in read('complement') if r['layer']=='text' and r['model_a']=='heron' and r['model_b']=='eynollah' and r['arm_b']=='H1a'}
        doc.append('<section><small>THE CASE FOR A SECOND DETECTOR</small><h2>Heron fills 23 of the 29 gaps in full-page Eynollah</h2><p>Each square is one of the 29 text patches where Eynollah missed the 80% coverage threshold. Filled squares show which gaps the combined regions close, by count.</p>')
        for arm,label in [('H2b2','Two horizontal bands'),('H2f','Cross split'),('H2e','Shifted grid')]:
            r=pairs[arm];n=int(r['patches'])-int(r['b_hits']);gain=int(r['union_hits'])-int(r['b_hits'])
            doc.append(f'<b>{label} · {gain} of {n} gaps closed</b><figure><svg viewBox="0 0 {30*n} 34" role="img"><title>{gain} additional patches, {n-gain} remaining</title>')
            for i in range(n):
                fill='#52647a' if i<gain else '#ececec'
                doc.append(f'<rect x="{i*30}" y="2" width="25" height="25" rx="3" fill="{fill}"/>')
            doc.append('</svg></figure>')
        doc.append('<p class="call">Full sheet: 326/355 hits. Adding two bands brings that to 345, and the shifted grid to 349. This is a union of region masks, not an OCR result. The production pipeline splits two sheets instead of using full pages.</p></section>')
    for layer in ['text','picture']:
        rows=[]
        for m,name in NAMES.items():
            items=[r for r in metrics if r['model']==m and r['layer']==layer]
            if not items:continue
            if m in pending:rows.append((name,'Waiting for all pages',None,None));continue
            val=lambda r:100*float(r[layer+'_macro'])
            best=max(items,key=val);base=next(r for r in items if r['arm']=='H1a')
            rows.append((name,best['arm'],val(base),val(best)))
        if layer=='text':
            doc.append('<section><small>02 / TEXT REGIONS · HIGHER IS BETTER</small><h2>How much text does tiling recover?</h2><p>Mean area covered within marked text patches, averaged over 37 pages. Each model gets its own best geometry. This rewards coverage, not precision.</p>')
        else:
            doc.append('<section><small>03 / ARTWORK</small><h2>Illustration boxes can hide real text</h2><p>Coverage of illustration patches on 33 pages. Heron finds almost all of the marked artwork even without tiling, but its full-page picture boxes also cover <b>34.4%</b> of sampled text area. Don’t discard everything inside them.</p>')
        doc.extend([bars(rows,100,['Full page','Best coverage · geometry below model'],True),'</section>'])
    p=read('patterns');rows=[]
    for arm,name in [('H1a','Full sheet'),('H3b','Two halves'),('H2f','Cross split'),('H2a3','Three strips'),('H1i','3 × 3 · 40%')]:
        a=[r for r in p if r['model']=='eynollah' and r['arm']==arm]
        rows.append((name,arm,*(sum(int(r[k]) for r in a) for k in ('text','matched'))))
    doc+=['<section><small>04 / THREE SEWING PATTERNS</small><h2>From 114 to 359 matched rows out of 364</h2><p>Eynollah text regions must cover 80% of a marked row. The second test matches individual line boxes one-to-one at IoU ≥ 0.5. These are distinct measures, not successive filters.</p>',bars(rows,364,['Region coverage','Matched line boxes']),'<p class="call">On sheet 066, three strips recovered 54/54 bottom prose rows versus 27/54 with two halves. A rule meant to reject hatching removed 22 rows because their components fell just below 16 pixels.</p></section>']
    rows=[]
    for m,name in list(NAMES.items())[:5]:
        items=[r for r in ocr if r['model']==m];best=min(items,key=lambda r:int(r['edits']))
        rows.append((name,best['arm'],int(best['edits']),int(best['edits'])))
    doc+=['<section><small>05 / OCR · FEWER EDITS IS BETTER</small><h2>The lowest error count isn’t a clear win</h2><p>98 transcribed lines, 4,995 characters. Only the region detector changes. DocLayout-DS saves three edits but splits two lines. The best of many settings on this sample may not generalize.</p>',bars([(n,s,25,b) for n,s,_,b in rows],64,['Current pipeline · 25 edits','Fewest edits per model']),'</section>']
    if not pending:
        a=Counter();b=Counter();g=Counter()
        for r in read('retention'):
            a[r['arm']]+=int(r['retained']);b[r['arm']]+=int(r['baseline_lines'])
        for r in read('g_recovery'):
            if r['layer']=='line' and r['lettering']=='1' and float(r['best_line_iou'])>=.5:g[r['arm']]+=1
        rows=[(n,k,100*a[k]/b[k],100*g[k]/21) for k,n in [('H1a','Full sheet'),('H2f','Cross split'),('H1c','2 × 2 · 70%'),('H2b2','Two bands'),('H2a3','Three strips'),('H1i','3 × 3 · 40%'),('H2e','Shifted grid')]]
        doc+=['<section><small>06 / EYNOLLAH LINE BOXES</small><h2>Does a new view keep what already worked?</h2><p>Different denominators: all baseline boxes versus 21 known omissions. Both require a box with IoU ≥ 0.5. The omissions came from the 70% grid, favoring that geometry. Retention measures consistency, not accuracy.</p>',bars(rows,100,['Existing boxes retained','Known omissions matched'],True),'</section>']
    return ''.join(doc)
