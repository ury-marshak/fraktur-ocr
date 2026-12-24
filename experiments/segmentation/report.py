"""Build local inspection pages; no server needed. Preserves the original scans."""
from pathlib import Path
from base64 import b64encode
import json
from html import escape
from io import BytesIO
from collections import Counter

from PIL import Image, ImageDraw
from compare import ROOT, run as compare

SCANS=Path('tmp/test-samples/bazar')
HERE=Path(__file__).parent
STYLE='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{margin:auto;padding:2vw;max-width:2000px;color:#172c39;background:#f5f5f1;font:16px/1.45 system-ui}a{color:#035e98}h1,h2{letter-spacing:-.025em}h1{margin:.3em 0}header{color:#537283;letter-spacing:.14em;font-weight:600;font-size:13px}p{max-width:92ch}nav{margin:1em 0;display:flex;gap:16px;flex-wrap:wrap}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}article,section{padding:14px;background:white;border-radius:7px;box-shadow:0 1px 2px #0002}article img{display:block;width:100%;height:auto}section img{display:block;max-width:100%;margin:12px 0}section{margin-bottom:14px;break-inside:avoid}summary{cursor:pointer}small{color:#456070}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}td,th{padding:.55em;text-align:right;border-bottom:1px solid #dae1e5}td:first-child,th:first-child{text-align:left}th{background:#163142;color:white}.table{overflow:auto}code{font:14px system-ui;white-space:pre-wrap}strong{font-size:18px}tr:hover{background:#e1f3fc}</style>'''

SHEET='''<style>
main{align-items:start}article{padding:10px;min-width:0}article.wide{grid-column:1/-1}
.preview{display:block;position:relative;margin:8px auto;max-width:1450px}
.preview svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.preview polygon{fill:#0091ff;fill-opacity:.12;stroke:#005ab8;stroke-width:1.5;vector-effect:non-scaling-stroke}
.tools{position:sticky;top:0;z-index:1;background:#f5f5f1;padding:10px 0;display:flex;align-items:center;gap:18px;flex-wrap:wrap;border-bottom:1px solid #ccd6db;margin-bottom:10px}
select{font:inherit;padding:4px}input{accent-color:#005ab8}body:has(#plain:checked) svg{display:none}
body:has(#size option[value=large]:checked) main{grid-template-columns:minmax(0,1fr);max-width:1450px;margin:auto}
body:has(#size option[value=small]:checked) main{grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr))}
body:has(#size option[value=small]:checked) article{grid-column:auto}
@media(max-width:1080px){main{grid-template-columns:minmax(0,1fr)}}
</style><div class="tools"><label>Preview size <select id="size"><option value="medium">Large · side by side</option><option value="large">Extra large · one per row</option><option value="small">Compact</option></select></label><label><input type="checkbox" id="plain"> Hide blue outlines</label></div>'''


def jpeg(img):
    buf=BytesIO();img.save(buf,'JPEG',quality=88,subsampling=0)
    return 'data:image/jpeg;base64,'+b64encode(buf.getvalue()).decode()


def percent(x,n):
    return f'{x/n:.1%}' if n else '—'


def summary(totals):
    rows=[]
    for label,s in totals.items():
        m=s['matched']
        rows.append(f"<tr><td>{label}<td>{s['left']:,}<td>{s['right']:,}<td>{m:,}<td>{percent(2*m,s['left']+s['right'])}<td>{s['edge_left']+s['edge_right']:,}<td>{percent(s['gp_equal'],m) if 'gp_equal' in s else '—'}<td>{percent(s['ey_equal'],m) if 'ey_equal' in s else '—'}")
    return '<div class="table"><table><tr><th>Pair<th>Left<th>Right<th>Matched<th>Box F1<th>Edge exclusions<th>GP equal<th>EY equal</tr>'+''.join(rows)+'</table></div>'


def snippet(img,box):
    l,t,r,b=box
    px=max(35,(r-l)//10);py=max(15,(b-t)//2)
    x=max(0,l-px);y=max(0,t-py)
    part=img.crop((x,y,min(img.width,r+px),min(img.height,b+py)))
    draw=ImageDraw.Draw(part);draw.rectangle((l-x-2,t-y-2,r-x+1,b-y+1),outline='#e41549',width=2)
    part.thumbnail((1150,240))
    return jpeg(part)


def gallery(img,stem,result,views,diag):
    entries=[]
    for i,g in enumerate(result['proposals']):
        readings=[]
        for name,index in g['hits'].items():
            if 'texts' in views[name]:
                gp,ey=views[name]['texts'][index]
                readings.append(f'<div><b>{name}</b> · GP: {escape(gp)} · EY: {escape(ey)}</div>')
        title=f"{stem[6:]} · #{i+1} · {', '.join(g['hits'])}"
        signals=', '.join(g['support']) or 'none'
        unique=' · Window only' if len(g['hits'])==g['windows'] else ''
        html=f'''<section id="{stem}-{i}"><a href="{stem}.html#novel"><strong>{title}</strong></a> · {g['windows']} windows{unique} · Other signals: {signals}
        <img loading="lazy" src="{snippet(img,g['box'])}" alt="Proposed detection">{''.join(readings)}</section>'''
        entries.append((g['windows'],len(g['hits']),html))
    for g in diag['candidates']:
        if g['method']=='G3':
            entries.append((-1,0,f'''<section><a href="{stem}.html#G3">{stem[6:]} · spacing gap</a><img src="{snippet(img,g['box'])}" alt="Gap"></section>'''))
    return entries


def run():
    compare()
    template=(HERE/'viewer.html').read_text()
    paths=sorted((ROOT/'comparisons').glob('*.json'))
    cards=[];entries=[];totals={};numbers=Counter()
    (ROOT/'previews').mkdir(exist_ok=True)
    for i,path in enumerate(paths):
        stem=path.stem;result=json.loads(path.read_text());stats=result['summary']
        diag=json.loads((ROOT/'diag'/path.name).read_text())
        views=json.loads((ROOT/'views'/path.name).read_text())
        rows=json.loads((Path('tmp/bazar')/stem/'lines.json').read_text())['lines']
        if views['A']['rect'][2]<views['A']['rect'][3]:
            views['frozen']=views['A']
        else:
            views['frozen']=dict(boxes=[r['box']+[r['region']] for r in rows],rect=views['A']['rect'],
                                 texts=[[r['raw'][k] for k in ('german_print','eynollah')] for r in rows])
        page=dict(stem=stem,diag=diag,views=views,pairs=result['details'],proposals=result['proposals'],
                  prev=paths[i-1].stem if i else None,next=paths[i+1].stem if i+1<len(paths) else None)
        body=template.replace('__DATA__',json.dumps(page,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c'))
        (ROOT/f'{stem}.html').write_text(body)
        for key,d in result['details'].items():
            totals.setdefault(key,Counter()).update(d['counts'])
        for key in ('lines','regions','G2','G3','G4','novel','two_windows'):
            numbers[key]+=stats[key]
        with Image.open(SCANS/f'{stem}.jpg') as img:
            entries.extend(gallery(img,stem,result,views,diag))
            w,h=img.size
            img.thumbnail((2000,2700),Image.Resampling.LANCZOS)
            img.save(ROOT/'previews'/f'{stem}.jpg',quality=91)
            shapes=[]
            for poly in diag['regions']:
                if len(poly)>=3:
                    points=' '.join(f'{x},{y}' for x,y in poly)
                    shapes.append(f'<polygon points="{points}"/>')
            cards.append(f'''<article class="{'wide' if w>h else 'portrait'}"><a href="{stem}.html"><strong>{stem[6:10]} · PDF {stem[-3:]}</strong></a> · {stats['regions']} regions · {stats['lines']} lines
            <a class="preview" href="{stem}.html"><img loading="lazy" width="{img.width}" height="{img.height}" src="previews/{stem}.jpg" alt="{stem} segmentation preview">
            <svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" aria-hidden="true">{''.join(shapes)}</svg></a>
            <small>G2 / G3 / G4: {stats['G2']} / {stats['G3']} / {stats['G4']}</small> ·
            <a href="{stem}.html#novel">{stats['novel']} G5 proposals</a> · <a href="{stem}.html#TL-TR">Overlaps</a></article>''')
    intro=f'''<title>Der Bazar · Experiment G</title><header>DER BAZAR &nbsp; / &nbsp; 1888 + 1898 &nbsp; / &nbsp; EXPERIMENT G</header>
    <h1>Segmentation contact sheet</h1><nav><a href="regions.pdf">Printable PDF</a><a href="contact.jpg">Single sheet</a><a href="proposals.html">Candidate crops</a><a href="proposals.html#repeated">Repeated across windows</a><a href="#results">Comparison table</a><a href="pages.tsv">Page TSV</a><a href="pairs.tsv">Pair TSV</a><a href="../bazar/index.html">Original OCR</a></nav>
    <p>{len(cards)} scans · {numbers['regions']:,} accepted regions · {numbers['lines']:,} recognized lines. Blue outlines show frozen regions. Select a scan to switch layers, zoom, and compare overlapping sections.</p>'''
    notes=f'''<h2>Where to start</h2><p><a href="bazar-1898-036.html#repeated">1898 / 036</a> · Two small-print lines all four windows found, beginning “Kindergarderobe”. <a href="bazar-1888-412.html#TL-TR">1888 / 412</a> · Inspect the overlap across dense advertisements. <a href="bazar-1888-066.html#novel">1888 / 066</a> · Compare the text band at the foot of the pattern sheet to the baseline. <a href="proposals.html#gaps">G3</a> · All three flags here are background or drawing details, not missing lines.</p>
    <h2 id="results">Detection consistency</h2><p>G2: {numbers['G2']} aligned rows. G3: {numbers['G3']} gaps. G4: {numbers['G4']} neural flags. Counts overlap and include artwork. G5 produced {numbers['novel']} clustered boxes with less than 20% summed baseline box coverage. Of these, {numbers['two_windows']} were supported by two or more windows. No detections were added to production.</p>
    <p>A 1200/2000 · B 1200/2400 · C 1200/2800 · D 1600/2400 · E 1600/3200 · F 1000/1600 (region / line input widths). Shift uses alternate tile origins at A's scale. TL, TR, BL, BR are 70% views. A is one full page even on the two landscape scans, where the original frozen baseline processed halves. The last five rows compare those two scans separately.</p>
    <p>Matching is one-to-one at IoU ≥ 0.50 inside the common area. Excludes seam-crossing boxes and close edge fragments. F1 = twice the matches divided by both eligible counts combined. GP/EY show equal normalized readings among matches only. Views overlap; these are comparisons, not unique lines or accuracy.</p>'''
    (ROOT/'index.html').write_text(STYLE+intro+SHEET+'<main>'+''.join(cards)+'</main>'+notes+summary(totals))
    entries.sort(key=lambda e:(-e[0],-e[1]));nav='<nav><a href="index.html">Contact sheet</a><a href="#repeated">Multiple windows</a><a href="#other">Other G5</a><a href="#gaps">G3</a></nav>'
    contents=['<title>G5 proposals</title><h1>Check possible omissions</h1>'+nav+'<p>Red indicates a proposal, not a confirmed line. Click the heading for page context. GP and EY are alternative-view readings, not reference text. G3 gap candidates appear last. “Window only” means no tested full-page variant proposed a matching box.</p>']
    for anchor,title,select in [('repeated','At least two windows',lambda n:n>=2),('other','Other scale or window proposals',lambda n:0<=n<2),('gaps','Spacing gaps',lambda n:n<0)]:
        subset=[html for n,_,html in entries if select(n)]
        contents.extend([f'<h2 id="{anchor}">{title} · {len(subset)}</h2>',*subset])
    (ROOT/'proposals.html').write_text(STYLE+''.join(contents))
    print(numbers)


if __name__=='__main__':
    run()
