"""Apply only scan-reviewed physical repairs; classifier outputs remain proposals."""
import json
from collections import Counter
from pathlib import Path
import shutil
from .prepare import OUT,L,M,read,save
from experiments.reading.report import connect,paragraphs
from experiments.reading.context import packets


def review(plan, answers):
    for c in plan['candidates']:
        c['score']=answers[c['key']]['probabilities']['print'] if c['key'] else None
        c['inspect']=c['score'] is not None and c['score'] >= .20
    for p in plan['pairs']:
        vote=answers[p['key']]
        p.update(choice=vote['choice'],score=vote['probabilities']['continue'])
    return plan


def repair(doc, trace, flags, spec):
    rows=doc['rows']
    original=set(rows)
    if doc['sha256']!=spec['sha256'] or trace['source_sha256']!=doc['sha256']:
        raise ValueError('Wrong scan for review')
    for key, fix in spec['lines'].items():
        i=int(key)
        if key in rows or flags[key]['prose'] or flags[key]['replace']:
            raise ValueError('Not a held row')
        src=trace['lines'][i]
        if src['id']!=i or src['box']!=fix['box'] or src['raw']!=fix['raw']:
            raise ValueError('Stale OCR evidence')
        rows[key]=dict(id=i,unit=flags[key]['unit'],box=fix['box'],raw=src['raw'],text=fix['text'],
                       review=flags[key]['review'],status='recovered',note='Scan-checked recovery · original ink retained')
        flags[key].update(search=True,prose=True,recovered=True)
    if 'masthead' in spec:
        i=len(trace['lines'])
        rows[str(i)]=dict(id=i,unit='Folio B2',box=spec['masthead'],text='Handarbeiten-Beilage',
                          raw={'german_print':'','eynollah':''},review=[],status='recovered',
                          note='Scan transcription · Folio B2 · no original OCR line')
        flags[str(i)]=dict(search=True,prose=True,replace=False,recovered=True,origin='Folio B2')
        doc['passages'].insert(2,dict(id=i,lines=[i],role='heading',text=rows[str(i)]['text'],seams=[],
                                     units=['Folio B2'],paragraphs=[dict(start=0,end=len(rows[str(i)]['text']),text=rows[str(i)]['text'],lines=[i])]))
    for edit in spec['edits']:
        before=edit['before']
        selected=[p for p in doc['passages'] if p['id'] in before]
        if [p['id'] for p in selected]!=before or [p['text'] for p in selected]!=edit['original']:
            raise ValueError('Stale passage')
        p=selected[0]
        p.update(text=edit['text'],lines=edit['lines'],seams=[],reviewed_sources=before)
        p['units']=list(dict.fromkeys(rows[str(i)]['unit'] for i in p['lines']))
        p['paragraphs']=list(paragraphs(p,rows))
        doc['passages']=[q for q in doc['passages'] if q['id'] not in before[1:]]
    ids=[str(i) for p in doc['passages'] for i in p['lines']]
    if len(set(ids))!=len(ids) or set(ids)!=set(rows) or not original<=set(ids):
        raise ValueError('Physical coverage mismatch')
    return doc


def build():
    ledger=read(Path(__file__).with_name('review.json'))
    answers={k:v for f in OUT.glob('results-*.json') for k,v in read(f).items()}
    pages={}
    totals=Counter()
    audit=[]
    for path in sorted(OUT.glob('??.json')):
        n=path.stem
        name='page'+n
        plan=review(read(path),answers)
        trace=read(L/name/'trace.json')
        doc=read(M/name/'reading.json')
        flags=read(L/name/'l3-eligibility.json')
        dest=OUT/name
        dest.mkdir(exist_ok=True)
        for c in plan['candidates']:
            totals['held']+=1
            totals['screened']+=bool(c['key'])
            totals['inspect']+=c['inspect']
            for k in ('bonn','heron','folio'):
                totals[k]+=bool(c[k])
            if c['inspect']:
                audit.append([n,c['id'],round(c['score'],3),bool(c['folio']),c['bonn'],c['heron'],ledger[n]['audit'][str(c['id'])]])
        for p in plan['pairs']:
            totals[p['choice']]+=1
            totals['high']+=p['score']>=.9
            p['texts']=[next(q['text'] for q in doc['passages'] if i in q['lines']) for i in [p['left'],p['right']]]
        if n in ledger:repair(doc,trace,flags,ledger[n])
        totals['lines']+=len(doc['rows'])
        pages[name]=doc
        save(dest/'audit.json',plan)
        save(dest/'eligibility.json',flags)
        shutil.copyfile(M/name/'scan.jpg',dest/'scan.jpg')
    connect(pages)
    for name,doc in pages.items():
        save(OUT/name/'reading.json',doc)
        (OUT/name/'reading.txt').write_text('\n\n'.join(p['text'] for p in doc['passages']))
    with (OUT/'translation-input.jsonl').open('w') as stream:
        for packet in packets(pages):
            stream.write(json.dumps(packet,ensure_ascii=False)+'\n')
    root=Path(__file__).parents[1]
    template=(root/'reading/viewer.html').read_text().replace('/*SCAN_CONTROLS*/',(root/'scan_controls.js').read_text())
    template=template.replace("load(pages.page10?'page10':page.value)","load('page13',158)")
    (OUT/'index.html').write_text(template.replace('/*DATA*/',json.dumps(pages,ensure_ascii=False).replace('<','\\u003c')))
    save(OUT/'summary.json',dict(counts=totals,review=audit))
    print(totals)
    for row in audit:print(*row)


if __name__=='__main__':build()
