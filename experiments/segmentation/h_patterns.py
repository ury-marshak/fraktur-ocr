"""Pattern-sheet annotations are scored per line (not per listing or page pixel)."""
from pathlib import Path
import json
import sys
import html
import numpy as np
from scipy.optimize import linear_sum_assignment
from h_run import ROOT, MODELS, PATTERNS
from h_audit import coverage,table

REF=Path(__file__).with_name('h3_reference.json')


def align(refs,dets):
    lines=[d['box'] for d in dets if d['kind']=='line']
    if not lines:return {}
    a=np.array(refs)[:,None,:];b=np.array(lines)[None,:,:]
    intersection=np.maximum(0,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(2)
    iou=intersection/((a[:,:,2:]-a[:,:,:2]).prod(2)+(b[:,:,2:]-b[:,:,:2]).prod(2)-intersection)
    # Maximize cardinality before total overlap. One merged box never earns two hits.
    ids,js=linear_sum_assignment((iou>=.5)*(len(refs)+1)+iou,maximize=True)
    return {i:float(iou[i,j]) for i,j in zip(ids,js) if iou[i,j]>=.5}


def score(page,p,blocks,key,data):
    for arm,ids in p['arms'].items():
        if any(v not in data for v in ids):continue
        local=arm.startswith('H3i')
        all_dets=[d for v in ids for d in data[v]['detections']]
        refs=[box for block in blocks for box in block.get('line_boxes',[])]
        matches=align(refs,all_dets) if key=='eynollah' and not local else {}
        offset=0
        for idx,block in enumerate(blocks):
            dets=data[ids[idx]]['detections'] if local else all_dets
            boxes=block.get('line_boxes',[])
            if local and boxes and key=='eynollah':matches=align(boxes,dets)
            for n,box in enumerate(boxes or [block['box']]):
                row=dict(page=page,arm=arm,model=key,block=block['id'],line=n+1 if boxes else 0)
                for layer in (['picture','advertisement','headline'] if key=='historic' else ['text','line'] if key=='eynollah' else ['text','picture']):
                    row["line_area" if layer=="line" else layer]=round(coverage(dets,box,layer)[0],5)
                row['match']=int((n if local else offset+n) in matches) if boxes and key=='eynollah' else ''
                yield row
            offset+=len(boxes)


def diagnostic(page,p,blocks):
    from infer import FusedLayout,detect,regions,components,cv2
    from h_run import image
    from scales import boxes
    main,line=FusedLayout('main'),FusedLayout('textline')
    gray=np.asarray(image(page,p));rows=[]
    for arm in ('H3a','H3b','H3c','H3h'):
        maps=[]
        for v in p['arms'][arm]:
            x,y,r,b=map(int,v.split('-'));g=gray[y:b,x:r]
            m=detect(g,main,1200,True)[0];l=detect(g,line,2000)[0];reg=regions(m,l)
            cc,stats,groups=components(l,reg)
            accepted=np.isin(cc,[i for _,group in groups for i in group])
            survived=np.zeros_like(l)
            for u,t,z,s,_ in boxes(g,m,l)[0]:
                survived[round(t*l.shape[0]/len(g)):round(s*l.shape[0]/len(g)),round(u*l.shape[1]/g.shape[1]):round(z*l.shape[1]/g.shape[1])]=1
            maps.append(((x,y,r,b),[m,l,reg>0,accepted,survived]))
        for block in blocks:
            for n,(a,t,u,s) in enumerate(block.get('line_boxes',[])):
                counts=np.zeros(5);area=0
                for (x,y,r,b),ms in maps:
                    i,j,k,z=max(a,x),max(t,y),min(u,r),min(s,b)
                    if k<=i or z<=j:continue
                    h,w=ms[0].shape;ix,iy=round((i-x)*w/(r-x)),round((j-y)*h/(b-y))
                    sl=np.s_[iy:max(iy+1,round((z-y)*h/(b-y))),ix:max(ix+1,round((k-x)*w/(r-x)))]
                    weight=(k-i)*(z-j);area+=weight
                    counts+=np.array([mask[sl].mean() for mask in ms])*weight
                if area:rows.append(dict(arm=arm,block=block['id'],line=n+1,**dict(zip(('main','line_mask','region','assigned','crop_box'),np.round(counts/area,4)))))
    table('pattern_stages.tsv',rows)


def main():
    pages=json.loads((ROOT/'plan.json').read_text());refs=json.loads(REF.read_text());rows=[];summary=[]
    if '--trace' in sys.argv:
        page='bazar-1888-066';diagnostic(page,pages[page],refs[page]);return
    for page in PATTERNS:
        p=pages[page];blocks=refs[page]
        for key in MODELS:
            path=ROOT/key/f'{page}.json'
            if not path.exists():continue
            data=json.loads(path.read_text())
            records=list(score(page,p,blocks,key,data));rows+=records
            for arm in p['arms']:
                subset=[r for r in records if r['arm']==arm and r['line']]
                if not subset:continue
                summary.append(dict(page=page,model=key,arm=arm,N=len(subset),**{col:sum(r[col]>=.8 for r in subset) if col in subset[0] else '' for col in ('text','picture','advertisement','headline','line_area')},matched=sum(r['match'] for r in subset) if key=='eynollah' else ''))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    table('pattern_lines.tsv',[{k:r.get(k,'') for k in fields} for r in rows]);table('patterns.tsv',summary)
    if '--strict' in sys.argv:assert len(summary)==sum(len(pages[n]['arms']) for n in PATTERNS)*len(MODELS)
    doc=['<meta charset=utf-8><title>H3 · Patterns</title><style>body{font:16px system-ui;margin:3%}td,th{padding:5px;text-align:right;border-bottom:1px solid #ccc}th{position:sticky;top:0;background:white}tr:hover{background:#def}</style><h1>H3 · Sewing patterns</h1><p>Counts on individually annotated rows only. Each text detector must cover ≥80% of a row by union. Eynollah matched = one-to-one box IoU ≥0.5. Historic artwork is not text. Dashes indicate unavailable values. H3i uses a separate known location for each block and is diagnostic only. <a href="pattern_lines.tsv">Details (including listings with line=0)</a> · <a href="pattern_stages.tsv">066 mask trace</a></p>']
    for page in PATTERNS:
        doc.append(f'<h2>{page}</h2><p>{sum(len(b.get("line_boxes",[])) for b in refs[page])} reference rows · <a href="../H3/ref/{page[-3:] if page.startswith("bazar") else "19"}-review.jpg">reference overlay</a></p>')
        doc.append('<table><tr><th>Arm<th>EY text<th>Heron<th>DS<th>DL<th>v8<th>EY line area<th>EY matched<th>Historic art')
        for arm in pages[page]['arms']:
            d={r['model']:r for r in summary if r['page']==page and r['arm']==arm}
            doc.append('<tr><td>'+arm+''.join('<td>'+str(d.get(key,{}).get(col,'–')) for key,col in [(k,'text') for k in ('eynollah','heron','ds','dl','v8')]+[('eynollah','line_area'),('eynollah','matched'),('historic','picture')]))
        doc.append('</table>')
    (ROOT/'patterns.html').write_text(''.join(doc))


if __name__=='__main__':main()
