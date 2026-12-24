"""Development-only pattern sweep; reuse identical full-height windows."""
import csv
import json
from statistics import mean
import cv2
from h_run import ROOT, PATTERNS, load, image, window
from h1_plan import axis
from h_simple import OUT, REF, lines, align, merge

WIDTHS={2:(50,55,60,65,70,75,80),3:(100/3,35,40,45,50,55,60),4:(25,35,40,45)}


def main():
    plan=json.loads((ROOT/'plan.json').read_text());refs=json.loads(REF.read_text())
    predict,_=load('eynollah');rows=[]
    for page in sorted(PATTERNS):
        p=plan[page];w,h=p['size'];im=image(page,p)
        gray=cv2.imread('tmp/H0/'+page+'-levels.png',0)
        targets=[b for block in refs[page] for b in block.get('line_boxes',[])]
        path=OUT/(page+'-strips.json')
        extra=json.loads(path.read_text()) if path.exists() else {}
        cache=json.loads((ROOT/'eynollah'/(page+'.json')).read_text())
        for views in json.loads((OUT/(page+'.json')).read_text()).values():
            cache.update({'-'.join(map(str,v['rect'])):v for v in views})
        cache.update(extra);full=cache[p['arms']['H1a'][0]]
        for n,widths in WIDTHS.items():
            for pct in widths:
                views=[]
                for x,r in axis(w,n,pct/100):
                    key=f'{x}-0-{r}-{h}'
                    if key not in cache:
                        cache[key]=extra[key]=window(predict,im,(x,0,r,h))
                        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(extra));tmp.replace(path)
                    views.append(cache[key])
                strips=[(v['rect'][0],v['rect'][2],lines(v)) for v in views]
                merged=merge(lines(full),strips,w,gray=gray,prefer_strips=True)
                matched=len(align(targets,[dict(kind='line',box=row[1]) for row in merged]))
                raw=len(align(targets,[d for v in [full,*views] for d in v['detections']]))
                rows.append(dict(page=page,n=n,width=round(pct,3),targets=len(targets),raw=raw,matched=matched,output=len(merged),seconds=round(sum(v['seconds'] for v in [full,*views]),3)))
                print(page,n,pct,raw,matched,len(extra),flush=True)
    with (OUT/'strips.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
    for n,widths in WIDTHS.items():
        for pct in widths:
            a=[r for r in rows if r['n']==n and r['width']==round(pct,3)]
            print(n,round(pct,2),[r['matched'] for r in a],sum(r['matched'] for r in a),round(mean(r['seconds'] for r in a),2))


if __name__=='__main__':main()
