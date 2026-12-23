"""Render the input-size sweep as a self-contained, filterable HTML comparison."""
from benchmark_resolution import base,out,norm,Levenshtein,Image,json,csv
from html import escape
from io import BytesIO
from base64 import b64encode

results=json.loads((out/'results.json').read_text())
rows=list(csv.DictReader((out/'lines.tsv').open(),delimiter='\t'))
settings=[r['setting'] for r in results]
ref=[r for r in rows if r['reference']]
N=sum(len(norm(r['reference'])) for r in ref)
source=Image.open(base/'deskewed.png')
boxes={r['id']:r['bbox'] for r in json.loads((base/'page06.json').read_text())['lines']}

def errors(row,k):return Levenshtein.distance(norm(row['reference']),norm(row[k]))

def picture(key):
    if key in boxes: im=source.crop(boxes[key])
    else:
        p,i=key[4:].split('_');im=Image.open(base.parent/f'geometry/auto-{p}/{i}.png')
    data=BytesIO();im.save(data,format='PNG');return b64encode(data.getvalue()).decode()

html=['''<!doctype html><meta charset=utf-8><title>German Print · resolution sweep</title><style>body{font:17px/1.5 system-ui;margin:2em auto;max-width:1080px;padding:0 12px;color:#142e40}table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:5px 9px;border-bottom:1px solid #ccd}th:first-child,td:first-child{text-align:left}tr:hover, tr.on{background:#def5ef}button,select{font:inherit;color:#006c67;cursor:pointer}button{border:none;background:transparent}article{padding:12px 0;border-bottom:1px solid #ccd}b{display:inline-block;min-width:150px}img{display:block;max-width:100%;margin:12px 0}nav{position:sticky;top:0;background:#edf2f4;padding:12px}small{color:#4a606f}.bad{color:#994900}.good{color:#006c67}</style><h1>German Print · input resolution</h1><p>April 1896: 32 body lines and 20 caption lines. ANNO: 40 lines from two scans. Counts are normalized character edits, not numbers of lines. Time is the median of three warm runs on the 156 lines of April 1896, including line resizing, excluding page preparation.</p><p>H = proportional line height in pixels; heights below 120 are centered on white. W = width as a percentage of proportional width. Heights 124 and 127 use the actual taller tensor. Baseline: H120 W100. Click a setting to inspect the readings below.</p><table><tr><th>Setting<th>Body<th>Captions<th>ANNO<th>Total<th>CER<th>Excl. cap76_2¹<th>Seconds</tr>''']
for j,r in enumerate(results):
    k=r['setting'];other=sum(errors(row,k) for row in ref if row['id']!='cap76_2')
    assert sum(errors(row,k) for row in ref)==r['total']
    print(k,r['total'],other,r['page06_s'])
    html.append(f'''<tr id="s{j}"><td><button onclick="pick({j})">{k}</button><td>{r['body']}<td>{r['captions']}<td>{r['anno']}<td>{r['total']}<td>{r['total']/N:.2%}<td>{other}<td>{r['page06_s']:.3f}</tr>''')
html.append(f'</table><small>¹ Total edits excluding the single clipped caption line. Full sample: {len(ref)} lines, {N} characters. Long ſ, hyphens and spacing are normalized for scoring. Text below is raw.</small><h2>Original crops and OCR</h2><nav><select onchange="pick(this.selectedIndex)">'+''.join(f'<option>{k}</option>' for k in settings)+'</select> <label><input type=checkbox checked onchange="update()"> Only changes vs baseline</label></nav>')
for row in ref:
    key=row['id'];html.append(f'<article><small>{key}</small><img src="data:image/png;base64,{picture(key)}"><div><b>Reference</b>{escape(row["reference"])}</div><div><b>Baseline · {errors(row,settings[0])}</b>{escape(row[settings[0]])}</div>')
    for k in settings:
        e=errors(row,k);css='bad' if e else 'good';changed=int(row[k]!=row[settings[0]])
        html.append(f'<section hidden class="{css}" data-changed="{changed}"><b>{k} · {e}</b>{escape(row[k])}</section>')
    html.append('</article>')
html.append('''<script>const sel=document.querySelector('select');function pick(i){sel.selectedIndex=i;update()}function update(){let i=sel.selectedIndex;document.querySelectorAll('tr[id]').forEach(r=>r.classList.toggle('on',r.id==='s'+i));for(let a of document.querySelectorAll('article')){let s=a.querySelectorAll('section');s.forEach((el,j)=>el.hidden=j!==i);a.hidden=document.querySelector('input').checked&&s[i].dataset.changed==='0'}}pick(%d)</script>'''%min(range(len(results)),key=lambda i:results[i]['total']))
(out/'comparison.html').write_text('\n'.join(html))
