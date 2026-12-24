"""Inspect the real production filter decisions on the right half of 066 (G cache)."""
import sys
import json
from pathlib import Path
import numpy as np
from fraktur_ocr.layout.regions import regions
from h_audit import table


def diagnose():
    cache=Path('tmp/segG/cache/bazar-1888-066-1.npz')
    with np.load(cache) as scan:
        main,lines=scan['main'],scan['lines']
    state={}
    def trace(frame,event,arg):
        if frame.f_code is not regions.__code__:return None
        if event=='return':state.update(frame.f_locals)
        return trace
    old=sys.gettrace();sys.settrace(trace)
    try:regions(main,lines)
    finally:sys.settrace(old)
    records=[]
    for i,(x,y,w,h,area) in enumerate(state['stats']):
        if not i or y+h<.87*main.shape[0] or w<38:continue
        heights=state['line_heights'][state['owners']==i]
        count=state['counts'][i];threshold=max(300,.12*area)
        rules=[]
        if h<9 or area<main.size*1e-4:rules.append('size')
        if count<threshold:rules.append('support')
        if heights.size>=3 and np.median(heights)<state['min_height']:rules.append('hatching')
        if x+w/2<45 or x+w/2>main.shape[1]-45:rules.append('edge')
        assert (not rules)==(i in state['boxes'])
        records.append(dict(id=i,x=round(4750+x*4750/main.shape[1]),y=round(y*7000/main.shape[0]),width=round(w*4750/main.shape[1]),height=round(h*7000/main.shape[0]),support=count,required=round(threshold,1),components=len(heights),median=float(np.median(heights)) if heights.size else '',minimum=state['min_height'],decision=','.join(rules) or 'keep'))
    table('filter.tsv',records)

if __name__=='__main__':diagnose()
