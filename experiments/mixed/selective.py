"""Replay the shipped B0 policy on independently transcribed mixed-source crops."""
import json
from pathlib import Path
import numpy as np
from rapidfuzz.distance.Levenshtein import distance
from fraktur_ocr.bonn import annotate
from fraktur_ocr.recognition.bonn import load
from .run import crop, digits, out, refs, rows


def main():
    results=json.loads((out/'predictions.json').read_text())
    ey,gp=results['EY-A0'],results['GP-A1']
    page=dict(lines=[dict(id=k,conflict=gp[k]!=ey[k]) for k in refs])
    annotate(page,[(None,None,None,np.asarray(crop(k,'A0'))) for k in refs],load(Path('tmp/bonn/models'),2))
    (out/'selective.json').write_text(json.dumps(page,ensure_ascii=False))
    for split in ('development','validation'):
        ids=[k for k in refs if rows[int(k.split('.')[0])-1]['split']==split]
        conflicts={l['id']:[b['normalized'] for b in l['bonn'].values()] for l in page['lines'] if l['id'] in ids and l['conflict']}
        print(split,len(ids),'conflicts',len(conflicts))
        for name,project in [('whole',str),('digits',digits)]:
            sample=[k for k in ids if name=='whole' or digits(refs[k])]
            changes=[k for k in sample if k in conflicts and project(ey[k])!=project(gp[k]) and all(project(gp[k])==project(b) for b in conflicts[k])]
            def err(k,p):return distance(p[k],refs[k]) if name=='whole' else int(digits(p[k])!=digits(refs[k]))
            print(name,len(sample),changes,sum(err(k,ey) for k in sample),'->',sum(err(k,gp if k in changes else ey) for k in sample))


if __name__=='__main__':main()
