"""Compare line voting and exact numeric sequences without selecting by truth."""
import json
from collections import Counter
from rapidfuzz.distance.Levenshtein import distance
from .cg_disputes import digits
from .cg_ocr import numbers, ROOT


def summarize(rows, model):
    votes = [r['gp'] if r['gp']==r[model] else r['ey'] for r in rows]
    delta = [distance(v,r['ref'])-r['ey_err'] for v,r in zip(votes,rows,strict=True)]
    return dict(edits=sum(r[model+'_err'] for r in rows), exact=sum(r[model]==r['ref'] for r in rows),
                num=sum(distance(numbers(r['ref']),numbers(r[model])) for r in rows),
                vote=sum(r['ey_err'] for r in rows)+sum(delta), better=sum(d<0 for d in delta),
                worse=sum(d>0 for d in delta),vote_numeric=sum(distance(numbers(r['ref']),numbers(v)) for v,r in zip(votes,rows,strict=True)))


if __name__=='__main__':
    out={}
    for version,path in [('2024-06-02',ROOT/'variants.json'),('2024-09-24',ROOT/'2024-09-24/scores.json'),('2025-05-14',ROOT/'2025-05-14/scores.json')]:
        rows=json.loads(path.read_text())
        for model in ('cg','cg_raw','levels'):
            m=summarize(rows,model)
            out[version+':'+model]=m
            print(version,model,m)
    for date in ('2024-09-24','2025-05-14'):
        rows=json.loads((ROOT/date/'disputes.json').read_text())
        for model in ('enh','levels'):
            tally=Counter()
            for r in rows:
                gp,ey,third,ref=[digits(r[k]) for k in ('german_print','eynollah',model,'ref')]
                assert gp!=ey
                tally['ey right']+=ey==ref
                tally['gp right']+=gp==ref
                tally['third right']+=third==ref
                tally['corrected']+=third==gp==ref
                tally['damaged']+=third==gp and ey==ref
                tally['wrong to wrong']+=third==gp and ref not in (gp,ey)
                tally['abstain']+=third not in (gp,ey)
                tally['vote right']+=(gp if third==gp else ey)==ref
            out[date+':disputes:'+model]=tally
            print(date,model,tally)
    both=Counter()
    a,b=[json.loads((ROOT/date/'disputes.json').read_text()) for date in ('2024-09-24','2025-05-14')]
    for r,t in zip(a,b,strict=True):
        assert r['id']==t['id'] and r['ref']==t['ref']
        gp,ey,ref=map(digits,[r['german_print'],r['eynollah'],r['ref']])
        switch=gp==digits(r['levels'])==digits(t['levels'])
        vote=gp if switch else ey
        both['switches']+=switch
        both['corrected']+=switch and vote==ref
        both['damaged']+=switch and ey==ref
        both['vote right']+=vote==ref
    print('both',both)
    out['both']=both
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
