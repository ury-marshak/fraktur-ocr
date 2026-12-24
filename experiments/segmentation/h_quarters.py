"""Extra Eynollah windows only for the three development pattern sheets."""
import json
from h_run import ROOT, PATTERNS, load, image, window
from h1_plan import axis


def main():
    plan=json.loads((ROOT/'plan.json').read_text())
    dest=ROOT/'simple';dest.mkdir(exist_ok=True)
    predict,_=load('eynollah')
    for page in PATTERNS:
        p=plan[page];w,h=p['size'];im=image(page,p)
        path=dest/(page+'.json')
        data=json.loads(path.read_text()) if path.exists() else {}
        for pct in (25,35,40,45):
            if str(pct) in data:continue
            data[str(pct)]=[window(predict,im,(x,0,r,h)) for x,r in axis(w,4,pct/100)]
            path.write_text(json.dumps(data))
            print(page,pct,sum(v['seconds'] for v in data[str(pct)]),flush=True)


if __name__=='__main__':main()
