"""Check the H sweep and independently check the previously inspected G recoveries."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

import cv2
import numpy as np
from h_run import ROOT, PILOT, MODELS, PATTERNS, CORPUS, sha
from h0 import REF, kind


def table(name, rows):
    if not rows:return
    with (ROOT/name).open('w') as file:
        out=csv.DictWriter(file, fieldnames=list(rows[0]), delimiter='\t')
        out.writeheader();out.writerows(rows)


def validate(v,w,h):
    x,y,r,b=v['rect']
    assert 0<=x<r<=w and 0<=y<b<=h and 0<v['seconds']<3600
    for obj in v['detections']:
        l,t,u,s=obj['box']
        assert x<=l<u<=r and y<=t<s<=b and obj['kind']==kind(obj['label'])
        if obj.get('polygon'):
            assert all(l<=a<=u and t<=c<=s for a,c in obj['polygon'])
        if obj['score'] is not None:assert 0<=obj['score']<=1


def pilot(pages):
    rows=[]
    for key in MODELS:
        d=json.loads((PILOT/f'{key}.json').read_text())
        assert d['reference_sha256']==sha(REF)
        validate(d['offset_test'],*pages[next(iter(d['pages']))]['size'])
        for name,res in d['pages'].items():
            assert res['source_sha256']==pages[name]['sha256']
            validate(res,*pages[name]['size'])
            assert res['stable'] and len(res['times'])==3
            rows.append(dict(model=key,page=name,median_s=round(median(res['times']),4),detections=len(res['detections']),peak_process_MiB=round(d['peak_rss_bytes']/2**20),load_s=round(d['load_seconds'],3),cold_s=round(d['cold_seconds'],3)))
    table('pilot.tsv',rows)


def coverage(dets,box,layer):
    x,y,r,b=box
    mask=np.zeros((b-y,r-x),'B')
    best=0
    for d in dets:
        if d['kind']!=layer:continue
        l,t,u,s=d['box'];i,j,k,m=max(x,l),max(y,t),min(r,u),min(b,s)
        if i>=k or j>=m:continue
        if 'polygon' in d:
            cv2.fillPoly(mask,[np.array(d['polygon'],np.int32)],1,offset=(-x,-y))
        else:mask[j-y:m-y,i-x:k-x]=1
        if layer=='line':
            a=(m-j)*(k-i);best=max(best,a/((s-t)*(u-l)+mask.size-a))
    return float(mask.mean()),best


def check(strict):
    pages=json.loads((ROOT/'plan.json').read_text());pilot(pages)
    with (CORPUS/'development.tsv').open() as f:
        dev={Path(r['file']).stem:r['sha256'] for r in csv.DictReader(f,delimiter='\t')}
    assert len(pages)==40 and {p:i['sha256'] for p,i in pages.items()}==dev
    out=[];audit=[];mismatches=[]
    for name,p in pages.items():
        proposals=Path('tmp/segG/comparisons')/(name+'.json')
        refs=[] if not proposals.exists() else [(n,obj['box']) for n,obj in enumerate(json.loads(proposals.read_text())['proposals'],1) if obj['windows']>=2]
        expected=set(sum(p['arms'].values(),[]))
        if name in PATTERNS and strict:assert 'H3i100' in p['arms']
        for key in MODELS:
            path=ROOT/key/f'{name}.json'
            data=json.loads(path.read_text()) if path.exists() else {}
            missing=expected-data.keys()
            for k,v in data.items():
                assert k=='-'.join(map(str,v['rect']))
                validate(v,*p['size'])
            audit.append(dict(page=name,model=key,required=len(expected),present=len(expected)-len(missing),missing=len(missing),seconds=round(sum(v['seconds'] for v in data.values()),3)))
            if key=='eynollah' and proposals.exists():
                keys=p['arms']['H3b' if name in ('bazar-1888-066','bazar-1888-221') else 'H1a']
                if all(k in data for k in keys):
                    recorded=json.loads((Path('tmp/bazar')/name/'lines.json').read_text())['lines']
                    actual=[d['box'] for k in keys for d in data[k]['detections'] if d['kind']=='line']
                    if sorted(actual)!=sorted(d['box'] for d in recorded):mismatches.append(name)
            if not refs or key=='historic':continue
            for arm,ids in p['arms'].items():
                if not all(v in data for v in ids):continue
                dets=[d for v in ids for d in data[v]['detections']]
                for n,box in refs:
                    negative=(name,n) in {('bazar-1888-486',2),('bazar-1888-486',3),('bazar-1898-083',4)}
                    for layer in (['text','line'] if key=='eynollah' else ['text']):
                        frac,iou=coverage(dets,box,layer)
                        out.append(dict(model=key,arm=arm,layer=layer,page=name,candidate=n,lettering=int(not negative),coverage=round(frac,5),hit=int(frac>=.8),best_line_iou=round(iou,5) if layer=='line' else ''))
    table('g_recovery.tsv',out);table('audit.tsv',audit)
    for key in MODELS:
        sub=[r for r in audit if r['model']==key]
        print(key,sum(v['present'] for v in sub),'of',sum(v['required'] for v in sub))
    print('Frozen mismatches:',mismatches)
    if strict:
        assert not any(r['missing'] for r in audit)
        assert len({(r['page'],r['candidate']) for r in out if r['lettering']})==21
        assert not mismatches


if __name__=='__main__':check('--strict' in sys.argv)
