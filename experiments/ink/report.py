"""Offline synchronized before/after viewer and per-arm scorecards."""
import base64
import json
from pathlib import Path
from .metrics import OUT,ARMS,read,summarize,write,MODELS,projection
from rapidfuzz.distance.Levenshtein import distance


def main():
    data=dict(names=ARMS,detail=read(OUT/'details.json'),models=MODELS)
    for name in ('refs','stress'):
        refs,preds,summary=summarize(name)
        assert len(preds)==(20 if name=='refs' else 19)
        data[name]=dict(refs=refs,preds=preds,summary=summary)
    layouts=[read(p) for p in sorted(OUT.glob('layout-*.json'))]
    write('layout.tsv',[l['stats'] for l in layouts])
    data['layout']=layouts
    subset=data['refs']['preds']['A16']
    for a in ('A15','A7','A16'):
        print(a,len(subset),[sum(distance(data['refs']['refs'][k]['text'],data['refs']['preds'][a][k][m]) for k in subset) for m in MODELS])
    for m in MODELS:
        for a,b in [('A3','A7'),('A0','A3'),('A7','A17'),('A7','A18')]:
            d=data['stress']
            def correct(k,arm):
                return projection(d['refs'][k]['text'],'digit')==projection(d['preds'][arm][k][m],'digit')
            changes=[int(correct(k,b))-int(correct(k,a)) for k in d['refs']]
            print(m,a,b,'fixed',changes.count(1),'lost',changes.count(-1))
    data['embedded']={f.stem:'data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode()
                      for f in (OUT/'detail').glob('*.png') if f.stem.split('-')[-1] in ('A0','A3','A6','A7','A17','A18','threshold')}
    template=Path(__file__).with_name('viewer.html').read_text()
    template=template.replace('/*CONTROLS*/',(Path(__file__).parents[1]/'scan_controls.js').read_text())
    (OUT/'index.html').write_text(template.replace('/*DATA*/',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')))


if __name__=='__main__':main()
