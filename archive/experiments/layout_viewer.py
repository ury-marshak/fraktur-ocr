"""Generate a local viewer without a web server or fetch requests."""
import json
from pathlib import Path
root=Path('tmp/expB')
scans={p.name[:4]:'../test-samples/'+p.name for p in sorted(Path('tmp/test-samples').glob('*.jpg'))}
ocr={y:{p.stem:json.loads(p.read_text()) for p in (root/y).glob('B[1-6].json')} for y in scans}
assert len(ocr)==12 and all(len(v)==6 for v in ocr.values())
html='''<!doctype html><meta charset=utf-8><title>Experiment B · full pages</title>
<style>body{margin:0;background:#ebeeef;color:#213344;font:15px system-ui}header{padding:12px;background:white;position:sticky;top:0;z-index:1}select,button,a{font:inherit;padding:4px;margin:0 4px}main{display:grid;grid-template-columns:60% 40%}#scan{width:100%;display:block}article{overflow:auto;height:calc(100vh - 100px);position:sticky;top:90px;padding:0 1em;line-height:1.5}p{margin:0;cursor:pointer}p:hover{background:#fff0b6}h4{margin:.9em 0 .2em}section{position:relative}#box{position:absolute;pointer-events:none;outline:3px solid #e42663;background:#ffda3538}small{display:block;margin-top:7px}</style>
<header>Issue<select id=y></select> Layout<select id=m><option value=B3>Integrated Eynollah</option><option value=B1>Early</option><option value=B2>Full</option><option value=B4>DocLayout-YOLO</option><option value=B5>OCRopus</option><option value=B6>No regions</option></select><button id=toggle>Original scan</button><a id=full target=_blank>Open image</a><a href=comparison.html>Scores</a><small>Hover over OCR to locate the line. Click to scroll to it. Colored regions · green lines · blue samples · red illustration control. Reading order is provisional.</small></header>
<main><section><img id=scan><div id=box hidden></div></section><article id=text></article></main><script>'''
html+='const scans='+json.dumps(scans)+',ocr='+json.dumps(ocr,ensure_ascii=False).replace('</','<\\/')+';'
html+='''const el=id=>document.getElementById(id),y=el('y'),m=el('m'),scan=el('scan'),box=el('box'),panel=el('text');let original=false;
for(const key of Object.keys(scans))y.add(new Option(key,key));
function render(){let year=y.value,arm=m.value,rows=ocr[year][arm];box.hidden=true;panel.replaceChildren();panel.scrollTop=0;
scan.src=original?scans[year]:`${year}/${arm}.jpg`;el('full').href=scan.src;el('toggle').textContent=original?'Overlay':'Original scan';
let last=0;for(let row of rows){if(row.region!==last){last=row.region;let h=document.createElement('h4');h.textContent='Region '+last;panel.append(h)}
let p=document.createElement('p');p.textContent=row.text||'[blank]';panel.append(p);
p.onmouseenter=()=>{let [x,t,r,b]=row.box,[w,h]=sizes[year];box.hidden=false;Object.assign(box.style,{left:x/w*100+'%',top:t/h*scan.clientHeight+'px',width:(r-x)/w*100+'%',height:(b-t)/h*scan.clientHeight+'px'})};p.onclick=()=>{p.onmouseenter();box.scrollIntoView({block:'center'})};p.onmouseleave=()=>box.hidden=true;}}
y.onchange=m.onchange=render;el('toggle').onclick=()=>{original=!original;render()};'''
from PIL import Image
html+='const sizes='+json.dumps({y:Image.open(root/p).size for y,p in scans.items()})+';render()</script>'
(root/'viewer.html').write_text(html)
